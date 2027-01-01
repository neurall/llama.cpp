#include "server-tray-fork.h"

#ifndef _WIN32
void tray_start(const std::string &, std::function<std::string()>, std::function<tray_memory()>, std::function<void()>) {}
void tray_stop() {}
#else
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>

#include "build-info.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace {
constexpr UINT MSG_ICON = WM_APP + 1, MSG_TEXT = WM_APP + 2;
constexpr UINT CMD_PAGE = 1, CMD_LOG = 2, CMD_QUIT = 3;

// which build runs: an old one may still run beside a new file
std::string version() { return "Sparky b" + std::to_string(llama_build_number()); }

struct tray {
    std::string url;
    std::function<std::string()> loaded;
    std::function<tray_memory()> memory;
    std::function<void()> quit;
    std::atomic<HWND> window{ nullptr };
    std::thread ui, asks;
    std::mutex mutex; // guards the three below
    std::condition_variable cv;
    bool stop = false, hover = false;
    std::string text = version();
    HWND log = nullptr; // its own log window, nullptr: a terminal of somebody started it
    UINT taskbar = 0;   // the taskbar is new (Explorer started again): the icon has to be told again

    NOTIFYICONDATAA data() {
        NOTIFYICONDATAA d = {};
        d.cbSize = sizeof d;
        d.hWnd = window;
        d.uID = 1;
        d.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        d.uCallbackMessage = MSG_ICON;
        d.hIcon = (HICON) LoadImageA(GetModuleHandleA(nullptr), MAKEINTRESOURCEA(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_SHARED);
        std::lock_guard<std::mutex> lock(mutex);
        snprintf(d.szTip, sizeof d.szTip, "%s", text.c_str());
        return d;
    }
    void tell(DWORD what) { NOTIFYICONDATAA d = data(); Shell_NotifyIconA(what, &d); }

    void menu() {
        HMENU m = CreatePopupMenu();
        AppendMenuA(m, MF_STRING | MF_GRAYED, 0, version().c_str());
        AppendMenuA(m, MF_SEPARATOR, 0, nullptr);
        AppendMenuA(m, MF_STRING, CMD_PAGE, "Open chat page");
        if (log) { AppendMenuA(m, MF_STRING, CMD_LOG, IsWindowVisible(log) ? "Hide log" : "Show log"); }
        AppendMenuA(m, MF_STRING, CMD_QUIT, "Quit Sparky");
        POINT at = {};
        GetCursorPos(&at);
        SetForegroundWindow(window); // without it the menu stays when the mouse clicks elsewhere
        const UINT c = TrackPopupMenu(m, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, at.x, at.y, 0, window, nullptr);
        DestroyMenu(m);
        if (c == CMD_PAGE) { page(); }
        if (c == CMD_LOG)  { const bool seen = IsWindowVisible(log); ShowWindow(log, seen ? SW_HIDE : SW_SHOW); if (!seen) { SetForegroundWindow(log); } }
        if (c == CMD_QUIT) { quit(); }
    }
    void page() { ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }

    static LRESULT CALLBACK proc(HWND w, UINT msg, WPARAM a, LPARAM b);

    void run_ui() {
        WNDCLASSA c = {};
        c.lpfnWndProc   = proc;
        c.hInstance     = GetModuleHandleA(nullptr);
        c.lpszClassName = "SparkyTray";
        RegisterClassA(&c);
        taskbar = RegisterWindowMessageA("TaskbarCreated");
        window = CreateWindowExA(0, c.lpszClassName, "Sparky", 0, 0, 0, 0, 0, nullptr, nullptr, c.hInstance, nullptr);
        if (!window) { return; }
        tell(NIM_ADD);
        // started by a double click: nobody else uses this console, its window goes until it is asked for
        DWORD pids[2];
        if (GetConsoleProcessList(pids, 2) == 1) {
            HWND con = GetConsoleWindow(), owner = con ? GetAncestor(con, GA_ROOTOWNER) : nullptr; // of Windows Terminal it is the owner
            log = owner ? owner : con;
            if (log) { // gone without a word it looks as if the program had ended
                ShowWindow(log, SW_HIDE);
                NOTIFYICONDATAA d = data();
                d.uFlags |= NIF_INFO;
                d.dwInfoFlags = NIIF_USER;
                snprintf(d.szInfoTitle, sizeof d.szInfoTitle, "%s runs beside the clock", version().c_str());
                snprintf(d.szInfo, sizeof d.szInfo, "Chat page: %s\nA click on the icon opens it, a right click shows this window again or ends Sparky.", url.c_str());
                Shell_NotifyIconA(NIM_MODIFY, &d);
            }
        }
        MSG m;
        while (GetMessageA(&m, nullptr, 0, 0) > 0) {
            TranslateMessage(&m);
            DispatchMessageA(&m);
        }
        tell(NIM_DELETE);
    }
    void run_asks() {
        std::string was = "?";
        auto last = std::chrono::steady_clock::time_point();
        for (;;) {
            bool mouse;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait_for(lock, std::chrono::seconds(2), [&] { return stop || hover; });
                if (stop) { return; }
                mouse = hover;
                hover = false;
            }
            const std::string now = loaded();
            const auto t = std::chrono::steady_clock::now();
            if (now == was && (!mouse || t - last < std::chrono::seconds(3))) { continue; }
            was = now;
            const std::string first = version() + "\n";
            std::string s = first + tray_text(memory(), 127 - first.size());
            last = std::chrono::steady_clock::now();
            { std::lock_guard<std::mutex> lock(mutex); text = std::move(s); }
            if (HWND w = window) { PostMessageA(w, MSG_TEXT, 0, 0); }
        }
    }
} * g_tray = nullptr;

LRESULT CALLBACK tray::proc(HWND w, UINT msg, WPARAM a, LPARAM b) {
    tray & t = *g_tray;
    if (msg == MSG_TEXT) { t.tell(NIM_MODIFY); return 0; }
    if (msg == MSG_ICON) {
        switch (LOWORD(b)) {
            case WM_MOUSEMOVE:   { std::lock_guard<std::mutex> lock(t.mutex); t.hover = true; } t.cv.notify_all(); break;
            case WM_LBUTTONUP: case NIN_BALLOONUSERCLICK: t.page(); break;
            case WM_RBUTTONUP:   t.menu(); break;
            default: break;
        }
        return 0;
    }
    if (msg == WM_CLOSE) { DestroyWindow(w); return 0; }
    if (msg == WM_DESTROY) { PostQuitMessage(0); return 0; }
    if (t.taskbar && msg == t.taskbar) { t.tell(NIM_ADD); return 0; }
    return DefWindowProcA(w, msg, a, b);
}
} // namespace

void tray_start(const std::string & url, std::function<std::string()> loaded, std::function<tray_memory()> memory, std::function<void()> quit) {
    if (g_tray) { return; }
    g_tray = new tray;
    SetConsoleTitleA(version().c_str());
    g_tray->url    = url;
    g_tray->loaded = std::move(loaded);
    g_tray->memory = std::move(memory);
    g_tray->quit   = std::move(quit);
    g_tray->ui     = std::thread([] { g_tray->run_ui(); });
    g_tray->asks   = std::thread([] { g_tray->run_asks(); });
}

void tray_stop() {
    if (!g_tray) { return; }
    { std::lock_guard<std::mutex> lock(g_tray->mutex); g_tray->stop = true; }
    g_tray->cv.notify_all();
    g_tray->asks.join();
    if (HWND w = g_tray->window) {
        if (g_tray->log) { ShowWindow(g_tray->log, SW_SHOW); } // what it says at the end is seen
        PostMessageA(w, WM_CLOSE, 0, 0);
    }
    g_tray->ui.join();
    delete g_tray;
    g_tray = nullptr;
}
#endif
