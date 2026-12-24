//! Bring the window forward for the control channel without taking keyboard focus.
//!
//! Occluded macOS windows stop running egui's `ui` pass, so UI-level control requests (synthetic
//! input, screenshots) need the window on screen. Activating the app for that
//! (`ViewportCommand::Focus`) steals keyboard focus from whatever the user is typing in, and their
//! keystrokes then land in FilmCraft as shortcuts. `orderFrontRegardless` orders the window to the
//! front without activating the app, so the key window (and the user's focus) stays where it is.

/// Order the app's windows to the front without activating the app (macOS). Returns whether it
/// did anything; elsewhere the caller only requests a repaint.
pub fn raise_without_focus() -> bool {
    #[cfg(target_os = "macos")]
    {
        let Some(mtm) = objc2::MainThreadMarker::new() else { return false };
        let app = objc2_app_kit::NSApplication::sharedApplication(mtm);
        let windows = app.windows();
        for w in windows.iter() {
            if w.isVisible() || w.isMiniaturized() {
                w.orderFrontRegardless();
            }
        }
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Raises all visible FilmCraft windows together when the user returns to FilmCraft from another
/// macOS application, so undocked floating panel windows come back on top of both the other app
/// and the main editor window instead of staying buried behind them.
pub struct ActivationRaiser {
    #[cfg(target_os = "macos")]
    was_active: bool,
}

impl ActivationRaiser {
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            was_active: true,
        }
    }

    pub fn poll(&mut self) {
        #[cfg(target_os = "macos")]
        {
            let Some(mtm) = objc2::MainThreadMarker::new() else { return };
            let app = objc2_app_kit::NSApplication::sharedApplication(mtm);
            let active = app.isActive();
            if !active {
                self.was_active = false;
                return;
            }
            if self.was_active {
                return;
            }
            self.was_active = true;
            let windows = app.windows();
            let normal: Vec<_> = windows.iter().filter(|w| w.isVisible() && !w.isMiniaturized() && w.level() == 0).collect();
            if normal.len() < 2 {
                return;
            }
            let main_win = app.mainWindow();
            let key_win = app.keyWindow();
            let is_same = |a: &objc2_app_kit::NSWindow, b: &Option<objc2::rc::Retained<objc2_app_kit::NSWindow>>| {
                b.as_deref().is_some_and(|other| std::ptr::eq(a, other))
            };
            // Bring the main workspace window forward first so undocked floating windows sit on
            // top of it (and above the previously active app).
            for w in &normal {
                if is_same(w, &main_win) {
                    w.orderFront(None);
                }
            }
            for w in &normal {
                if !is_same(w, &main_win) && !is_same(w, &key_win) {
                    w.orderFront(None);
                }
            }
            // If the user clicked a specific floating window, keep it frontmost.
            for w in &normal {
                if is_same(w, &key_win) && !is_same(w, &main_win) {
                    w.orderFront(None);
                }
            }
        }
    }
}

/// Restack within the active editor only. Never make a floating window key or
/// use the system-wide floating level over another application.
#[cfg(target_os = "macos")]
pub fn raise_monitor() {
    let Some(mtm) = objc2::MainThreadMarker::new() else { return };
    let app = objc2_app_kit::NSApplication::sharedApplication(mtm);
    if !app.isActive() {
        return;
    }
    let Some(key) = app.keyWindow() else { return };
    let windows = app.windows();
    let siblings: Vec<_> = windows.iter().filter(|w| w.isVisible() && !w.isMiniaturized() && w.level() == 0 && !std::ptr::eq(&**w, &*key)).collect();
    for window in &siblings {
        let name = window.title().to_string();
        if siblings.len() == 1 || name.contains("Program") || name.contains("Source") {
            window.orderFront(None);
        }
    }
}
