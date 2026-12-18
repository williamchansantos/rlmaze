import os
import sys

OFFSCREEN = "--offscreen" in sys.argv or sys.platform != "win32"
if OFFSCREEN:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from experiments import BASELINE, RESULTS_DIR, greedy_rollout, train
from utils import MAZE

PER_ROW = 9       # captures per row
GAP = 14          # white space between captures, in pixels
LABEL_H = 46      # height of the "Step n" label above each capture
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


def capture_window():
    """Screenshot of the pygame window (frame and title bar), as a Surface."""
    import ctypes
    from ctypes import wintypes

    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32

    def declare(func, restype, *argtypes):
        func.restype, func.argtypes = restype, argtypes

    declare(user32.GetWindowRect, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    declare(user32.GetClientRect, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT))
    declare(user32.ClientToScreen, wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.POINT))
    declare(user32.GetWindowDC, wintypes.HDC, wintypes.HWND)
    declare(user32.ReleaseDC, ctypes.c_int, wintypes.HWND, wintypes.HDC)
    declare(user32.PrintWindow, wintypes.BOOL, wintypes.HWND, wintypes.HDC, wintypes.UINT)
    declare(gdi32.CreateCompatibleDC, wintypes.HDC, wintypes.HDC)
    declare(gdi32.CreateCompatibleBitmap, wintypes.HBITMAP, wintypes.HDC, ctypes.c_int, ctypes.c_int)
    declare(gdi32.SelectObject, wintypes.HGDIOBJ, wintypes.HDC, wintypes.HGDIOBJ)
    declare(gdi32.GetDIBits, ctypes.c_int, wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT)
    declare(gdi32.DeleteObject, wintypes.BOOL, wintypes.HGDIOBJ)
    declare(gdi32.DeleteDC, wintypes.BOOL, wintypes.HDC)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                    ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]

    hwnd = pygame.display.get_wm_info()["window"]
    window, client, origin = wintypes.RECT(), wintypes.RECT(), wintypes.POINT(0, 0)
    user32.GetWindowRect(hwnd, ctypes.byref(window))
    user32.GetClientRect(hwnd, ctypes.byref(client))
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    width, height = window.right - window.left, window.bottom - window.top

    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    try:
        previous = gdi32.SelectObject(memory_dc, bitmap)
        printed = user32.PrintWindow(hwnd, memory_dc, 2)          # 2 = PW_RENDERFULLCONTENT
        gdi32.SelectObject(memory_dc, previous)
        if not printed:
            raise OSError("PrintWindow failed")
        header = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=width, biHeight=-height,
                                  biPlanes=1, biBitCount=32, biCompression=0)
        pixels = ctypes.create_string_buffer(width * height * 4)
        if gdi32.GetDIBits(memory_dc, bitmap, 0, height, pixels, ctypes.byref(header), 0) != height:
            raise OSError("GetDIBits failed")
    finally:
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)
        user32.ReleaseDC(hwnd, window_dc)

    raw = pixels.raw                                               # BGRX, top row first
    rgb = bytearray(width * height * 3)
    rgb[0::3], rgb[1::3], rgb[2::3] = raw[2::4], raw[1::4], raw[0::4]
    shot = pygame.image.frombuffer(bytes(rgb), (width, height), "RGB")

    # Check that the screenshot shows the frame pygame just drew (10 x 10 sample points, with a tolerance)
    inner = pygame.Rect(origin.x - window.left, origin.y - window.top, client.right, client.bottom)
    drawn = pygame.display.get_surface()
    if not shot.get_rect().contains(inner) or inner.size != drawn.get_size():
        raise OSError("unexpected window geometry")
    matches = 0
    for i in range(10):
        for j in range(10):
            x, y = int((i + 0.5) * inner.width / 10), int((j + 0.5) * inner.height / 10)
            seen = shot.get_at((inner.left + x, inner.top + y))
            matches += all(abs(a - b) <= 40 for a, b in zip(seen[:3], drawn.get_at((x, y))[:3]))
    if matches < 97:
        raise OSError(f"the captured window does not show the current frame ({matches}/100 sample points match)")

    # Keep the visible window: the title bar on top and the 1-pixel border around the maze.
    visible = pygame.Rect(inner.left - 1, 0, inner.width + 2, inner.bottom + 1).clip(shot.get_rect())
    return shot.subsurface(visible).copy()


def replay(maze, path, real_window):
    """Show the agent at each position of the path and collect one picture per position."""
    frames = []
    for i, pos in enumerate(path):
        maze.move_Robot(list(pos))
        if real_window:
            for _ in range(8 if i == 0 else 3):        # give Windows time to show and repaint the window
                pygame.event.pump()
                pygame.time.wait(60)
            frames.append(capture_window())
        else:
            frame = maze.screen.copy()
            pygame.draw.rect(frame, BLACK, frame.get_rect(), 1)
            frames.append(frame)
    return frames


def render(method, seed=0):
    agent, config, _ = train(method, BASELINE[method], seed)
    reached, path = greedy_rollout(agent, config)

    maze = MAZE(config)
    kind = "off-screen frames"
    if OFFSCREEN:
        frames = replay(maze, path, real_window=False)
    else:
        try:
            frames = replay(maze, path, real_window=True)
            kind = "window screenshots"
        except (OSError, ValueError) as error:
            print(f"  could not capture the window ({error}); drawing the frames instead")
            frames = replay(maze, path, real_window=False)

    # Lay the pictures out in rows with a step label above each one.
    pygame.font.init()
    font = pygame.font.Font(None, 40)
    fw, fh = frames[0].get_size()
    rows = (len(frames) + PER_ROW - 1) // PER_ROW
    columns = min(len(frames), PER_ROW)
    sheet = pygame.Surface((GAP + columns * (fw + GAP), GAP + rows * (LABEL_H + fh + GAP)))
    sheet.fill(WHITE)
    for i, frame in enumerate(frames):
        x = GAP + (i % PER_ROW) * (fw + GAP)
        y = GAP + (i // PER_ROW) * (LABEL_H + fh + GAP)
        sheet.blit(font.render(f"Step {i}", True, BLACK), (x, y + 8))
        sheet.blit(frame, (x, y + LABEL_H))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"trained_agent_{method}.png")
    pygame.image.save(sheet, out)
    outcome = f"reaches the goal in {len(path) - 1} moves" if reached else "does NOT reach the goal"
    print(f"{method}: greedy policy {outcome}: {path}")
    print(f"  wrote {out} ({kind}, {fw}x{fh} pixels each)")


if __name__ == "__main__":
    for method in ("QLearning", "DQN"):
        render(method)
    pygame.quit()
