"""Side by side film: fans off, and the AI bending the smoke. Backdrop: Mumbai night lights from AirQ's own data."""
import sys, numpy as np, subprocess
from bend import *
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image, ImageDraw, ImageFont
W, H, FPS = 960, 640, 20; th = np.load(__import__("os").environ.get("BRAIN", "brains.npz"))["ai"]; seed = int(sys.argv[1]); out = sys.argv[2]; T = 12.
L = np.load("lights.npy"); L = np.clip(L / np.percentile(L, 99.3), 0, 1)**.8
ny, nx = L.shape; w = int(ny * 1.5); L = L[:, :w] if w <= nx else L[:int(nx / 1.5)]; L = zoom(L, (H / L.shape[0], W / L.shape[1]), order=1)[:H, :W]
city = np.stack([L * .55, L * .36, L * .16], -1) * .62 + np.array([.010, .016, .035])
F = lambda s: ImageFont.truetype("/usr/share/fonts/" + FONT, s)
import glob; FONT = next(f for f in ("google-noto/NotoSans-Bold.ttf", "google-noto-vf/NotoSans[wght].ttf", "dejavu-sans-fonts/DejaVuSans-Bold.ttf", "liberation-sans-fonts/LiberationSans-Bold.ttf") if glob.glob("/usr/share/fonts/" + glob.escape(f)))
class Dye:
    """Fine smoke for the picture only, carried by the same airflow the AI is scored on."""
    def __init__(s, b): s.ny, s.nx = H // 2, W // 2; s.c = np.zeros((s.ny, s.nx)); s.h = LX / s.nx; s.J, s.I = np.meshgrid(np.arange(s.nx, dtype=float), np.arange(s.ny, dtype=float)); X, Y = (s.J + .5) * s.h, (s.I + .5) * s.h; s.Y = Y; s.src = np.exp(-(((X - .05) / .010)**2 + ((Y - .20) / .009)**2))
    def step(s, b, i):
        U, V = b.spd[i] * np.cos(b.ang[i]), b.spd[i] * np.sin(b.ang[i]); k = (s.ny / b.ny, s.nx / b.nx); u, v = zoom(b.u, k, order=1) + U, zoom(b.v, k, order=1) + V; n = 3; d = b.dt / n / s.h
        for _ in range(n): s.c = np.clip(map_coordinates(s.c, [s.I - v * d, s.J - u * d], order=1, mode="constant"), 0, None) * .998 + b.dt / n * 30 * s.src
        g = int(SCHOOL[0] / s.h) + 12; s.c[np.abs(s.Y[:, 0] - b.now) < MOUTH, g:g + 26] *= .2
def paint(b, dye, title, catch, dose):
    c = zoom(dye.c, 2, order=1)[::-1][:H, :W]; c = 1 - np.exp(-c * 1.25); glow = gaussian_filter(c, 16) * .55
    sy = LY - b.now; cx, cy = SCHOOL[0] / LX * W, (1 - sy / LY) * H; yy, xx = np.mgrid[:H, :W]; d = np.hypot(xx - cx, yy - cy); R = RS / LX * W
    hot = np.array([1., .26, .10]); core = np.array([1., .80, .42]); img = city.copy(); img += glow[..., None] * hot * .55; a = c[..., None]; img = img * (1 - .75 * a) + a * (hot * (1 - a) + core * a)
    for k in range(8):                                                       # fan jets, cyan
        p = b.f[k]; x0 = FX[k % 4] / LX * W; top = k >= 4; ys = yy if top else H - yy; img += (p * .75 * np.exp(-((xx - x0) / (16 + ys * .05))**2) * np.exp(-ys / 190))[..., None] * np.array([.08, .62, .95])
    ring = np.exp(-((d - R * 1.25) / 3.2)**2) + .30 * np.exp(-((d - R * 1.25) / 14)**2); safe = np.exp(-dose * 9); col = np.array([.25, 1., .62]) * safe + np.array([1., .22, .22]) * (1 - safe); img += ring[..., None] * col
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)); D = ImageDraw.Draw(im)
    fy, M = (1 - b.now / LY) * H, MOUTH / LX * W; pulse = int(150 + 105 * min(1, catch))                     # the filter: a glowing mouth
    for g, q in ((14, 40), (8, 90), (4, 255)): D.rounded_rectangle([cx + 30 - g, fy - M - g, cx + 62 + g, fy + M + g], 12, outline=(0, int(pulse * q / 255), int(pulse * q / 255)), width=3)
    for z in range(5): D.line([cx + 36, fy - M + 10 + z * (2 * M - 20) / 4, cx + 56, fy - M + 10 + z * (2 * M - 20) / 4], fill=(0, pulse, pulse), width=4)
    D.text((cx + 76, fy - 14), "FILTER", font=F(22), fill=(120, 245, 245)); D.text((cx - 40, cy + R * 1.25 + 8), "SCHOOL", font=F(22), fill=(240, 244, 250))
    s = R * .55; D.rectangle([cx - s, cy - s * .2, cx + s, cy + s * .7], fill=(240, 244, 250)); D.polygon([(cx - s * 1.2, cy - s * .2), (cx, cy - s), (cx + s * 1.2, cy - s * .2)], fill=(240, 244, 250)); D.rectangle([cx - s * .18, cy + s * .15, cx + s * .18, cy + s * .7], fill=(30, 40, 60))
    for k in range(8): x0 = FX[k % 4] / LX * W; y = 0 if k >= 4 else H - 10; g = int(70 + 185 * b.f[k]); D.rounded_rectangle([x0 - 26, y, x0 + 26, y + 10], 4, fill=(int(g * .25), int(g * .8), g))
    D.text((28, 24), title, font=F(34), fill=(255, 255, 255)); return im
class Snap: pass
def snap(b): z = Snap(); z.f, z.now, z.ny, z.nx = b.f.copy(), b.now, b.ny, b.nx; return z
def shot(a):
    i, b0, k0, b1, k1, c0, c1, d0, d1, v0, v1 = a; y0, y1 = Snap(), Snap(); y0.c, y1.c = k0.astype(float), k1.astype(float)
    fr = Image.new("RGB", (2 * W + 12, H + 96), (6, 8, 14)); fr.paste(paint(b0, y0, "Fans off", c0, d0), (0, 0)); fr.paste(paint(b1, y1, "AI bending the smoke", c1, d1), (W + 12, 0)); D = ImageDraw.Draw(fr)
    for x, v, c in ((28, v0, (255, 150, 70)), (W + 40, v1, (60, 240, 230))):
        D.text((x, H + 26), "Smoke caught", font=F(30), fill=(190, 200, 215)); D.rounded_rectangle([x + 240, H + 32, x + 760, H + 64], 8, fill=(28, 34, 48)); D.rounded_rectangle([x + 240, H + 32, x + 240 + max(12, 520 * v), H + 64], 8, fill=c); D.text((x + 776, H + 24), f"{100*v:.0f}%", font=F(32), fill=(255, 255, 255))
    if i in (60, 100, 150, 220): fr.save(f"frame_{seed}_{i}.png")
    return fr.tobytes()
if __name__ == "__main__":
    from multiprocessing import Pool
    off, on = Box(seed), Box(seed); y0, y1 = Dye(off), Dye(on); d0 = d1 = s0 = s1 = c0 = c1 = G0 = G1 = T0 = T1 = 0.; seen = []; Q = []
    for i in range(off.N):
        g0, f0, e0 = off.step(i, np.zeros(8)); seen.append(on.see()); g1, f1, e1 = on.step(i, brain(th, seen[max(0, i - 1)], None)); d0 += .25 * (e0 - d0); d1 += .25 * (e1 - d1); y0.step(off, i); y1.step(on, i)
        c0 += .2 * (g0 / (f0 + 1e-9) - c0); c1 += .2 * (g1 / (f1 + 1e-9) - c1)
        if i * .05 > 2.5: G0 += g0; T0 += f0; G1 += g1; T1 += f1; s0 += e0; s1 += e1
        Q.append((i, snap(off), y0.c.astype("f4"), snap(on), y1.c.astype("f4"), c0, c1, d0, d1, G0 / (T0 + 1e-9), G1 / (T1 + 1e-9)))
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2*W+12}x{H+96}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(10) as P:
        for b in P.imap(shot, Q, chunksize=4): p.stdin.write(b)
    p.stdin.close(); p.wait(); print("seed", seed, "caught off/on: %.0f%% / %.0f%%, school on vs off %.0f%%" % (100 * G0 / T0, 100 * G1 / T1, 100 * s1 / max(s0, 1e-9)))
