//! Optional Apple Silicon Base+ encoder. Keep the model loaded across prompts and passes.
//! Only CPU buffers cross the pipe. The tracker owns its Metal tensors and memory bank.
use super::{DType, Device, Tensor, VisionFeatures, normalized_chw};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

// Local FP16 conversion of the pinned Base+ checkpoint, 1024 square input.
// No executable from a project, prompt or downloaded model is trusted by name.
const ARTIFACTS: &[(&str, u64, &str)] = &[
    ("encoder-worker", 64592, "c64887412d0f430ca614dd51ade0189d7309fcda080121297e2a2ddf7696557f"),
    ("encoder.mlmodelc/analytics/coremldata.bin", 243, "d29695ed6be9feda80e5e148bf8aa38a69e77d2cdfeb54131871b0d3d3cec7b9"),
    ("encoder.mlmodelc/coremldata.bin", 370, "10755d75dc1d4587707cd9b86b683fd603323cba6492bb2756476df66562c036"),
    ("encoder.mlmodelc/model.mil", 256244, "36b36b4ddba5364968e689fe12337c105db8f18901eb579f147f607ccb67ed2e"),
    ("encoder.mlmodelc/weights/weight.bin", 152855616, "f7b36b0a60e5246e0dc4b3ab291ae0b6326cdaa0bda066eadd9c6f2cb65c7033"),
];

fn verify(dir: &Path) -> io::Result<()> {
    for &(name, size, sha) in ARTIFACTS {
        let path = dir.join(name);
        let info = path.symlink_metadata()?;
        if info.is_file() && info.len() == size {
            let mut hash = Sha256::new();
            io::copy(&mut std::fs::File::open(path)?, &mut hash)?;
            if format!("{:x}", hash.finalize()) == sha {
                continue;
            }
        }
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unverified Core ML file {name}")));
    }
    Ok(())
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
type Output = [Vec<u8>; 3];
pub(super) struct Ticket(mpsc::Receiver<io::Result<Output>>);
struct Request {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    reply: mpsc::Sender<io::Result<Output>>,
}
impl Request {
    fn run(&self, input: &mut impl Write, output: &mut impl Read, bytes: &mut Vec<u8>) -> io::Result<Output> {
        let chw = normalized_chw(&self.pixels, self.width as usize, self.height as usize).map_err(io::Error::other)?;
        bytes.clear();
        for v in chw {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        input.write_all(bytes)?;
        let mut read = |side: usize| -> io::Result<Vec<u8>> {
            let mut buffer = vec![0; 256 * side * side * 2];
            output.read_exact(&mut buffer)?;
            Ok(buffer)
        };
        Ok([read(256)?, read(128)?, read(64)?])
    }
}

pub(super) struct Encoder {
    worker: Mutex<Option<Process>>,
    sender: mpsc::SyncSender<Request>,
}
impl Encoder {
    pub(super) fn open(dir: &Path) -> io::Result<Self> {
        verify(dir)?;
        let mut child = Process(
            Command::new(dir.join("encoder-worker"))
                .arg(dir.join("encoder.mlmodelc"))
                .arg("gpu")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?,
        );
        let mut input = child.0.stdin.take().ok_or_else(|| io::Error::other("missing Core ML input"))?;
        let mut output = child.0.stdout.take().ok_or_else(|| io::Error::other("missing Core ML output"))?;
        let (sender, rx) = mpsc::sync_channel::<Request>(1);
        std::thread::Builder::new().name("filmcraft-coreml".into()).spawn(move || {
            let mut bytes = Vec::with_capacity(3 * 1024 * 1024 * 4);
            for req in rx {
                let result = req.run(&mut input, &mut output, &mut bytes);
                let failed = result.is_err();
                let _ = req.reply.send(result);
                if failed {
                    break;
                }
            }
        })?;
        Ok(Self { worker: Mutex::new(Some(child)), sender })
    }
    pub(super) fn active(&self) -> bool {
        self.worker.lock().is_ok_and(|w| w.is_some())
    }
    pub(super) fn submit(&self, pixels: &[u8], width: u32, height: u32) -> Option<Ticket> {
        if !self.active() {
            return None;
        }
        let (reply, rx) = mpsc::channel();
        let req = Request { pixels: pixels.to_vec(), width, height, reply };
        match self.sender.try_send(req) {
            Ok(()) => Some(Ticket(rx)),
            Err(mpsc::TrySendError::Full(_)) => None,
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.disable("worker exited");
                None
            }
        }
    }
    fn disable(&self, error: &str) {
        if let Ok(mut slot) = self.worker.lock()
            && slot.take().is_some()
        {
            eprintln!("Core ML encoder unavailable ({error}). Retrying with the standard encoder.");
        }
    }
    pub(super) fn finish(&self, ticket: Ticket, device: &Device) -> Option<VisionFeatures> {
        let result = ticket.0.recv_timeout(Duration::from_secs(30)).map_err(io::Error::other).and_then(|v| v).and_then(|[a, b, c]| {
            let upload = |bytes: &[u8], side: usize| {
                Tensor::from_raw_buffer(bytes, DType::F16, &[1, 256, side, side], device).and_then(|t| t.to_dtype(DType::F32)).map_err(io::Error::other)
            };
            Ok(VisionFeatures { feat_s0: upload(&a, 256)?, feat_s1: upload(&b, 128)?, feat_s2: upload(&c, 64)? })
        });
        match result {
            Ok(features) => Some(features),
            Err(e) => {
                self.disable(&e.to_string());
                None
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unverified_worker_never_runs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("encoder-worker"), vec![0; 64592]).unwrap();
        assert_eq!(verify(dir.path()).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
    #[test]
    fn short_response_is_not_an_encoded_frame() {
        let (reply, _) = mpsc::channel();
        let req = Request { pixels: vec![0; 4], width: 1, height: 1, reply };
        let mut bytes = Vec::new();
        let error = req.run(&mut io::sink(), &mut io::empty(), &mut bytes).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }
}
