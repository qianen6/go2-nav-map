"""Go2 试验台：边走边建图 + 网页点图导航（Wi-Fi，经狗上中继）。

浏览器打开 http://localhost:8790
地图建在狗的 odom 坐标系里（开机时的位置为原点），雷达去畸变点云持续累加。
点地图设目标 → 出发：A* 在“累积地图 + 最近 1 s 点云”上规划，低速跟随；停止/异常/卡住都发 StopMove。
"""
import argparse, os, heapq, json, math, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dds_net import configure
from unitree_sdk2py.core import channel
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--iface', default=os.environ.get('GO2_IFACE', 'wlan0'), help='电脑上连到狗的网卡名（WSL 里用 ip addr 查）')
ap.add_argument('--peer', default=os.environ.get('GO2_IP'), required=os.environ.get('GO2_IP') is None, help='狗的 IP')
ap.add_argument('--port', type=int, default=8790)
ap.add_argument('--max-vx', type=float, default=0.5); ap.add_argument('--max-yaw', type=float, default=1.0)
ap.add_argument('--radius', type=float, default=0.22, help='硬避让半径：机身半宽 0.16 + 余量')
ap.add_argument('--soft', type=float, default=0.70, help='离障碍这个距离以内开始加代价，越近越贵')
a = ap.parse_args()
a.max_vx = min(a.max_vx, 0.8); a.max_yaw = min(a.max_yaw, 1.2)

configure(channel, a.iface, a.peer)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.go2.sport.sport_client import SportClient
ChannelFactoryInitialize(1, a.iface)

RES = 0.05; HALF = 10.0; N = int(2 * HALF / RES)      # 地图坐标原点周围 20 m x 20 m
# 占据栅格（log-odds 整数）：被打中 +HIT，射线穿过 -MISS；>= OCC_TH 算障碍。人走开后几秒内被射线清掉。
HIT, MISS, LMAX, LMIN, OCC_TH = 3, 1, 30, -10, 6
lock = threading.RLock()
S = {'odom': None, 'pose': None, 't_pose': 0., 't_cloud': 0., 'recent': [], 'L': np.zeros((N, N), np.int16),
     'T': [0., 0., 0.], 'match': {'score': 0., 'shift_cm': 0., 'rot_deg': 0., 'frames': 0},
     'mapping': True, 'goal': None, 'nav': 'idle', 'msg': '', 'path': [], 'cmd': (0., 0.)}

def to_cell(x, y): return int((x + HALF) / RES), int((y + HALF) / RES)
def to_world(i, j): return -HALF + (i + .5) * RES, -HALF + (j + .5) * RES      # i,j 可以是小数（平滑后的路线）
def apply_T(T, x, y):
    c, s_ = math.cos(T[2]), math.sin(T[2]); return c * x - s_ * y + T[0], s_ * x + c * y + T[1]

def on_state(m):
    odom = (float(m.position[0]), float(m.position[1]), float(m.position[2]), float(m.imu_state.rpy[2]), float(m.body_height))
    with lock:
        T = S['T']; x, y = apply_T(T, odom[0], odom[1])
        S['odom'] = odom; S['pose'] = (x, y, odom[2], math.atan2(math.sin(odom[3] + T[2]), math.cos(odom[3] + T[2])), odom[4])
        S['t_pose'] = time.monotonic()

# 扫描匹配用的“似然场”：障碍格 1.0，周围 1 格 0.6、2 格 0.3；每 0.5 s 重算一次
LF = {'f': None, 't': 0., 'n': 0}
def likelihood():
    now = time.monotonic()
    if LF['f'] is None or now - LF['t'] > 0.5:
        with lock: occ = S['L'] >= OCC_TH
        f = occ.astype(np.float32); P = np.pad(occ, 2)
        for k, w in ((1, .6), (2, .3)):
            d = np.zeros_like(occ)
            for di in range(-k, k + 1):
                for dj in range(-k, k + 1):
                    if di * di + dj * dj <= k * k: d |= P[2 + di:2 + di + N, 2 + dj:2 + dj + N]
            f = np.maximum(f, d * np.float32(w))
        LF['f'] = f; LF['t'] = now; LF['n'] = int(occ.sum())
    return LF['f'], LF['n']

DXY = np.arange(-0.10, 0.101, 0.025); DTH = np.radians(np.arange(-3, 3.01, 0.75))
CAND = np.array([(dx, dy, dt) for dt in DTH for dx in DXY for dy in DXY], np.float32)   # 9x9x9 个候选
ZERO = int(np.argmin(np.abs(CAND).sum(1)))
RNG = np.random.default_rng(0)
def scan_match(pts, pivot):
    """在当前校正附近搜索 ±10 cm / ±3°，让这帧点云和已有地图最吻合。返回 (dx,dy,dθ,score) 或 None。"""
    f, n_occ = likelihood()
    if n_occ < 300 or len(pts) < 150: return None
    sub = pts[RNG.choice(len(pts), min(500, len(pts)), replace=False)] - pivot
    c, s_ = np.cos(CAND[:, 2])[:, None], np.sin(CAND[:, 2])[:, None]
    X = c * sub[:, 0] - s_ * sub[:, 1] + pivot[0] + CAND[:, 0:1]
    Y = s_ * sub[:, 0] + c * sub[:, 1] + pivot[1] + CAND[:, 1:2]
    I = ((X + HALF) / RES).astype(np.int32).clip(0, N - 1); J = ((Y + HALF) / RES).astype(np.int32).clip(0, N - 1)
    score = f[I, J].mean(1); best = int(np.argmax(score))
    # 只有明显更好才挪，避免在特征少的地方乱跳
    if score[ZERO] < 0.4 and score[best] < 0.4: return (0., 0., 0., -float(score[best]))   # 对不上：不校正，也别清图
    if score[best] < 0.25 or score[best] < score[ZERO] + 0.04: return (0., 0., 0., float(score[ZERO]))
    return (*map(float, CAND[best]), float(score[best]))

STEPS = np.arange(1, 101, dtype=np.float32) * RES                           # 射线采样，最远 5 m
RAW = {'msg': None, 'n': 0, 't': 0.}
RAW_EV = threading.Event()
def on_cloud(m):                      # DDS 回调：只存最新一帧，立刻返回
    RAW['msg'] = m; RAW['n'] += 1; RAW['t'] = time.monotonic(); RAW_EV.set()
def cloud_worker():
    while True:
        RAW_EV.wait(1.0); RAW_EV.clear(); m = RAW['msg']; RAW['msg'] = None
        if m is None: continue
        try: _on_cloud(m)
        except Exception:
            import traceback; print('CLOUD ERROR', traceback.format_exc(), flush=True)
threading.Thread(target=cloud_worker, daemon=True).start()

UDP = {'t': 0., 'n': 0, 'lost': 0, 'seq': 0}
def udp_worker():
    """接收狗上 go2-scan-udp 发来的压缩 2D 扫描（每帧几 KB，Wi-Fi 下不容易整帧丢）。"""
    import socket, struct
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sk.bind(('0.0.0.0', 9870)); sk.settimeout(1.0)
    hdr = struct.Struct('<I5fdH')
    while True:
        try: data, _ = sk.recvfrom(65536)
        except socket.timeout: continue
        if data[:4] != b'G2SC' or len(data) < 4 + hdr.size: continue
        seq, ox, oy, oz, yaw, bh, _, n = hdr.unpack_from(data, 4)
        pts = np.frombuffer(data, dtype='<i2', count=2 * n, offset=4 + hdr.size).reshape(n, 2).astype(np.float32) / 100.
        if UDP['seq'] and seq > UDP['seq'] + 1: UDP['lost'] += seq - UDP['seq'] - 1
        UDP['seq'] = seq; UDP['t'] = time.monotonic(); UDP['n'] += 1
        try: process_xy(pts, (ox, oy, oz, yaw, bh))
        except Exception:
            import traceback; print('UDP ERROR', traceback.format_exc(), flush=True)
threading.Thread(target=udp_worker, daemon=True).start()

def _on_cloud(m):
    if m.header.frame_id != 'odom': return
    if time.monotonic() - UDP['t'] < 1.0: return             # 狗上压缩包正常时，不再处理大点云
    with lock: odom = S['odom']
    if odom is None: return
    n = m.width * m.height; ps = m.point_step; off = {f.name: f.offset for f in m.fields}
    buf = np.frombuffer(bytes(m.data), dtype=np.uint8)[:n * ps].reshape(n, ps)
    xyz = np.stack([buf[:, off[c]:off[c] + 4].copy().view('<f4')[:, 0] for c in 'xyz'], 1)
    xyz = xyz[np.isfinite(xyz).all(1)]
    ground = odom[2] - max(odom[4], 0.25)
    h = xyz[:, 2] - ground
    xyz = xyz[(h > 0.08) & (h < 0.70)]                                     # 去地面、去高处
    dx, dy = xyz[:, 0] - odom[0], xyz[:, 1] - odom[1]; cy_, sy_ = math.cos(odom[3]), math.sin(odom[3])
    bx, by = dx * cy_ + dy * sy_, -dx * sy_ + dy * cy_                    # 机身坐标
    body = (np.abs(bx) < 0.40) & (np.abs(by) < 0.20)                       # 机身+腿的矩形（0.80 x 0.40）
    xyz = xyz[~body & (np.hypot(dx, dy) < 5.0)]
    process_xy(xyz[:, :2], odom)

def process_xy(xyz, odom):
    """xyz: odom 坐标下已过滤好的障碍点 (n,2)；odom: 这帧对应的狗位姿。"""
    with lock: T = list(S['T']); mapping = S['mapping']
    def to_map(T):
        c, s_ = math.cos(T[2]), math.sin(T[2])
        return np.stack([c * xyz[:, 0] - s_ * xyz[:, 1] + T[0], s_ * xyz[:, 0] + c * xyz[:, 1] + T[1]], 1).astype(np.float32)
    pts = to_map(T); ox, oy = apply_T(T, odom[0], odom[1]); bad = False
    lm =S.get('last_match_odom'); moved = lm is None or math.hypot(odom[0] - lm[0], odom[1] - lm[1]) > 0.02 or abs(math.atan2(math.sin(odom[3] - lm[2]), math.cos(odom[3] - lm[2]))) > math.radians(1)
    if mapping and moved:                                                   # 静止时不匹配，避免被噪声带着漂
        S['last_match_odom'] = (odom[0], odom[1], odom[3])
        r_ = scan_match(pts, np.array([ox, oy], np.float32))
        if r_ is not None:
            ddx, ddy, ddt, sc = r_; bad = sc < 0
            if ddx or ddy or ddt:
                ddx, ddy, ddt = 0.5 * ddx, 0.5 * ddy, 0.5 * ddt              # 每次只采纳一半，平滑
                cd, sd = math.cos(ddt), math.sin(ddt); tx, ty = T[0] - ox, T[1] - oy
                T = [cd * tx - sd * ty + ox + ddx, sd * tx + cd * ty + oy + ddy, T[2] + ddt]
                pts = to_map(T); ox, oy = apply_T(T, odom[0], odom[1])
            with lock:
                S['T'] = T; mt = S['match']; mt['score'] = round(sc, 2); mt['frames'] += 1
                mt['shift_cm'] = round(math.hypot(T[0], T[1]) * 100, 1); mt['rot_deg'] = round(math.degrees(T[2]), 1)
    ij = ((pts + HALF) / RES).astype(np.int32); ok = (ij >= 0).all(1) & (ij < N).all(1); ij = ij[ok]
    t = time.monotonic()
    with lock:
        S['recent'] = [(tt, q) for tt, q in S['recent'] if t - tt < 0.5] + [(t, ij)]; S['t_cloud'] = t
    if not mapping or not len(ij): return
    if bad: return                                                      # 本帧和地图对不上，不写图
    # 射线清除：从狗到每个命中点之间的格子“看到是空的”
    sel = pts[ok][:: max(1, len(ij) // 1500)]
    vx_, vy_ = sel[:, 0] - ox, sel[:, 1] - oy; d = np.hypot(vx_, vy_) + 1e-6
    mask = STEPS[None, :] < (d[:, None] - 2 * RES)
    rx = ox + vx_[:, None] / d[:, None] * STEPS[None, :]; ry = oy + vy_[:, None] / d[:, None] * STEPS[None, :]
    fi = ((rx[mask] + HALF) / RES).astype(np.int32); fj = ((ry[mask] + HALF) / RES).astype(np.int32)
    k = (fi >= 0) & (fi < N) & (fj >= 0) & (fj < N)
    free = np.unique(fi[k] * N + fj[k]); hit = np.unique(ij[:, 0] * N + ij[:, 1])
    free = np.setdiff1d(free, hit, assume_unique=True)
    with lock:
        Lf = S['L'].reshape(-1)
        Lf[free] = np.maximum(Lf[free] - MISS, LMIN)
        Lf[hit] = np.minimum(Lf[hit] + HIT, LMAX)

subs = [ChannelSubscriber('rt/sportmodestate', SportModeState_), ChannelSubscriber('rt/utlidar/cloud_deskewed', PointCloud2_)]
subs[0].Init(on_state, 10); subs[1].Init(on_cloud, 10)
def watchdog():
    while True:
        time.sleep(1)
        if S['t_cloud'] and time.monotonic() - S['t_cloud'] > 2:
            print(f"点云超过 2 s 没更新（DDS 原始帧最近 {time.monotonic() - RAW['t']:.1f}s 前，共 {RAW['n']} 帧），重新订阅", flush=True)
            import faulthandler, sys as _s; faulthandler.dump_traceback(file=_s.stdout)
            try:
                nsub = ChannelSubscriber('rt/utlidar/cloud_deskewed', PointCloud2_); nsub.Init(on_cloud, 10); subs.append(nsub)
            except Exception as e: print('重订阅失败', e, flush=True)
            time.sleep(3)
threading.Thread(target=watchdog, daemon=True).start()
client = SportClient(); client.SetTimeout(1.0); client.Init()

SOFT_COST = 12.0                                                         # 贴着避让区边缘时每格额外代价（随距离平方衰减到 0）
def dist_field(occ, max_m):
    """每格到最近障碍的距离（米，8 邻域逐圈扩张，最多算到 max_m）。"""
    K = cells(max_m); d = np.full(occ.shape, np.float32(K * RES + RES)); cur = occ.copy(); d[cur] = 0.
    for k in range(1, K + 1):
        P = np.pad(cur, 1); nxt = cur.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj: nxt |= P[1 + di:1 + di + N, 1 + dj:1 + dj + N]
        d[nxt & ~cur] = k * RES; cur = nxt
    return d
def penalty(dist, rad):
    """离障碍越近越贵：从 rad（不可进入边界）到 soft 之间按平方从 SOFT_COST 降到 0。"""
    soft = max(a.soft, rad + 2 * RES)
    x = np.clip((soft - dist) / (soft - rad), 0., 1.)
    return (SOFT_COST * x * x).astype(np.float32)
def cells(m): return max(1, int(math.ceil(m / RES)))
def dilate(occ, radius_m):
    k = cells(radius_m); out = np.zeros_like(occ); P = np.pad(occ, k)
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if di * di + dj * dj <= k * k: out |= P[k + di:k + di + N, k + dj:k + dj + N]
    return out
def plan_maps(occ):
    with lock: hard, soft = a.radius, max(a.soft, a.radius + RES)
    dist = dist_field(occ, max(soft, hard + 2 * RES)); blocked = dist <= hard; near = (dist <= soft) & ~blocked
    return blocked, near
def free_start(blocked, s):
    k = cells(a.radius); blocked[max(s[0] - k, 0):s[0] + k + 1, max(s[1] - k, 0):s[1] + k + 1] = False

def obstacles():
    with lock:
        occ = S['L'] >= OCC_TH
        for _, ij in S['recent']: occ[ij[:, 0], ij[:, 1]] = True
    return occ

def astar(blocked, s, g, near=None):
    if blocked[g]: return None
    openq = [(0., s)]; came = {s: None}; cost = {s: 0.}
    nb = [(1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while openq:
        _, u = heapq.heappop(openq)
        if u == g:
            p = []
            while u: p.append(u); u = came[u]
            return p[::-1]
        for di, dj, c in nb:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < N and 0 <= v[1] < N) or blocked[v]: continue
            nc = cost[u] + c * (1. + (near[v] if near is not None else 0.))
            if nc < cost.get(v, 1e18):
                cost[v] = nc; came[v] = u; heapq.heappush(openq, (nc + math.hypot(g[0] - v[0], g[1] - v[1]), v))
    return None

def stop_move():
    for _ in range(3):
        try: client.StopMove(); return
        except Exception: time.sleep(.05)

VY_MAX = 0.3
MIN_V = 0.20                                  # 实测：0.12 m/s 只挪 3–5 cm，0.2 才真正走
MIN_WZ = 0.60                                 # 实测：原地 0.25 rad/s 基本不转，0.5 只到一半，0.8 正常
_FX = np.arange(-0.36, 0.361, 0.06); _FY = np.arange(-0.18, 0.181, 0.06)
FOOT = np.array([(x, y) for x in _FX for y in _FY if abs(x) > 0.33 or abs(y) > 0.15], np.float32)   # 机身 0.72x0.36 的边框
_BODY = np.array([(x, y) for x in np.arange(-0.38, 0.381, 0.04) for y in np.arange(-0.20, 0.201, 0.04)], np.float32)
def body_cells(px, py, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    X = px + _BODY[:, 0] * c - _BODY[:, 1] * s_; Y = py + _BODY[:, 0] * s_ + _BODY[:, 1] * c
    return set(zip(((X + HALF) / RES).astype(int).tolist(), ((Y + HALF) / RES).astype(int).tolist()))
def footprint_hit(occ, px, py, yaw, vx, vy, wz, T, ignore=None):
    """以 (vx,vy,wz) 走 T 秒，途中 3 个时刻的机身边框有没有压到障碍格（ignore=当前身下的格子不算）。"""
    for t in (T / 3, 2 * T / 3, T):
        th = yaw + wz * t; c, s_ = math.cos(yaw + wz * t / 2), math.sin(yaw + wz * t / 2)
        x = px + (vx * c - vy * s_) * t; y = py + (vx * s_ + vy * c) * t
        c2, s2 = math.cos(th), math.sin(th)
        X = x + FOOT[:, 0] * c2 - FOOT[:, 1] * s2; Y = y + FOOT[:, 0] * s2 + FOOT[:, 1] * c2
        I = ((X + HALF) / RES).astype(np.int32); J = ((Y + HALF) / RES).astype(np.int32)
        ok = (I >= 0) & (I < N) & (J >= 0) & (J < N)
        for i, j in zip(I[ok][occ[I[ok], J[ok]]].tolist(), J[ok][occ[I[ok], J[ok]]].tolist()):
            if not ignore or (i, j) not in ignore: return True
    return False

def plan_once(occ, pose, goal):
    """返回 (path_world 或 None, 说明)。"""
    s0 = to_cell(pose[0], pose[1]); g0 = to_cell(*goal); note = ''
    for rad in (a.radius, max(0.17, a.radius - 0.05)) if a.radius > 0.17 else (a.radius,):
        dist = dist_field(occ, max(a.soft, rad + 2 * RES)); blocked = dist <= rad; near = penalty(dist, rad)
        k = cells(rad); blocked[max(s0[0] - k, 0):s0[0] + k + 1, max(s0[1] - k, 0):s0[1] + k + 1] = False
        g = g0
        if not (0 <= g[0] < N and 0 <= g[1] < N): return None, '目标超出地图'
        if blocked[g]:                                            # 目标落在避让区：挪到 0.4 m 内最近的空格
            R = cells(0.4); best = None
            for di in range(-R, R + 1):
                for dj in range(-R, R + 1):
                    v = (g[0] + di, g[1] + dj)
                    if 0 <= v[0] < N and 0 <= v[1] < N and not blocked[v] and di * di + dj * dj <= R * R:
                        if best is None or di * di + dj * dj < best[0]: best = (di * di + dj * dj, v)
            if best is None: note = '目标周围 0.4 m 都被占'; continue
            g = best[1]; note = '目标被占，已挪到附近空地'
        path = astar(blocked, s0, g, near)
        if path is not None and len(path) > 4:
            arr = np.array(path, np.float32)
            for _ in range(6):
                sm = arr.copy(); sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                bad = blocked[np.round(sm[:, 0]).astype(int), np.round(sm[:, 1]).astype(int)]
                sm[bad] = arr[bad]; arr = sm
            path = [(float(i), float(j)) for i, j in arr]
        if path is not None:
            if rad < a.radius: note = (note + '；' if note else '') + f'通道窄，临时把避让半径收到 {rad:.2f} m'
            return [to_world(*c) for c in path], note
        note = '通道被堵住或被围住'
    return None, note

def navigate(goal):
    """控制（10 Hz，轻量）与规划（后台线程，约 3 Hz）分开：规划慢也不会让 Move 断档。"""
    gx, gy = goal; t0 = time.monotonic(); hist = []; msg = '到达目标'
    P = {'path': None, 'occ': None, 'fail': None, 'run': True}
    def planner():
        while P['run']:
            try:
                with lock: pose = S['pose']
                occ = obstacles(); path, note = plan_once(occ, pose, (gx, gy))
                P['occ'] = occ; P['note'] = note
                if path is None: P['fail'] = (P['fail'] or time.monotonic())
                else:
                    P['fail'] = None; P['path'] = path
                    with lock: S['path'] = path[::3] + [path[-1]]
            except Exception as e: print('PLAN ERROR', repr(e), flush=True)
            time.sleep(0.5)
    th = threading.Thread(target=planner, daemon=True); th.start()
    try:
        while P['path'] is None and P['fail'] is None and time.monotonic() - t0 < 3: time.sleep(0.02)
        nxt = time.monotonic()
        while True:
            now = time.monotonic()
            with lock:
                if S['nav'] != 'running': msg = '已手动停止'; break
                pose = S['pose']; age_p = now - S['t_pose']; age_c = now - S['t_cloud']; vmax, ymax = a.max_vx, a.max_yaw
            if age_p > 0.4: msg = f'状态数据过期 {age_p:.1f}s'; break
            if age_c > 10: msg = f'点云中断超过 10 s（{age_c:.0f}s）'; break
            if age_c > 0.8:                                                   # 点云短暂中断：原地停下等，恢复后接着走
                with lock: S['cmd'] = (0., 0.); S['cmd3'] = (0., 0., 0.); S['why'] = f'点云中断 {age_c:.1f}s，原地等待恢复'
                client.StopMove(); time.sleep(0.1); hist = []; nxt = time.monotonic(); continue
            if now - t0 > 180: msg = '超时 180 s'; break
            # 连续 1.5 s 规划不出路线才放弃（偶尔被路过的人挡一下不算）
            if P['fail'] and now - P['fail'] > 5.0: msg = '5 s 内找不到可通行路径：' + (P.get('note') or ''); break
            px, py, _, pyaw, _ = pose; dist = math.hypot(gx - px, gy - py)
            if dist < 0.15: break
            why = ''
            pts = P['path'] or [(gx, gy)]; tgt = pts[-1]
            k0 = min(range(len(pts)), key=lambda k: (pts[k][0] - px) ** 2 + (pts[k][1] - py) ** 2)
            look = min(1.0, 0.5 + 0.8 * vmax)                        # 前瞻 0.5–1.0 m：太短会左右晃
            for q in pts[k0:]:
                if math.hypot(q[0] - px, q[1] - py) >= look: tgt = q; break
            c_, s_ = math.cos(pyaw), math.sin(pyaw)
            def body(q): dx_, dy_ = q[0] - px, q[1] - py; return dx_ * c_ + dy_ * s_, -dx_ * s_ + dy_ * c_
            bx, by = body(tgt); err = math.atan2(by, bx)               # 朝前瞻点的航向误差
            nbx, nby = body(pts[k0])                                   # 离路线的横向偏差（左正）
            spd = vmax * min(1., dist / (0.3 + 0.5 * vmax))
            if abs(err) < 1.0:
                vx = spd * max(0.25, math.cos(err)) ** 2               # 偏得越多越慢
                wz = max(-ymax, min(ymax, 1.2 * err))                  # 主要靠转头对准
                vy = max(-0.15, min(0.15, 1.0 * nby)) if abs(nby) > 0.04 else 0.   # 侧移只用来小幅贴回路线
            else:
                vx = 0.; vy = 0.; wz = max(-ymax, min(ymax, 1.2 * err)); why = '拐角大，先原地转向'
            if P['fail']: vx = vy = wz = 0.; why = f"暂时找不到路线（{P.get('note','')}），原地等待 {now - P['fail']:.0f}/5 s"
            elif P.get('note'): why = P['note']
            # 平滑：每 0.1 s 线速度最多变 0.1 m/s
            pv = S.get('cmd3', (0., 0., 0.))
            vx = max(pv[0] - 0.15, min(pv[0] + 0.1, vx)); vy = max(pv[1] - 0.06, min(pv[1] + 0.06, vy))
            wz = max(pv[2] - 0.2, min(pv[2] + 0.2, wz))                     # 转向每 0.1 s 最多变 0.2 rad/s
            occ = P['occ']; under = body_cells(px, py, pyaw) if occ is not None else None
            # ---- 脱困中：按计划倒车/侧移，不走正常控制 ----
            R = P.get('rec')
            if R:
                moved = math.hypot(px - R['x0'], py - R['y0'])
                if moved >= R['dist'] or now > R['until'] or footprint_hit(occ, px, py, pyaw, *R['v'], 0., 0.4, under):
                    P['rec'] = None; P['blocked_since'] = None; hist = []      # 脱困结束，回到正常导航（规划线程会重算路线）
                else:
                    vx, vy, wz = R['v'][0], R['v'][1], 0.; why = R['why']
            if not P.get('rec'):
                if occ is not None and (abs(vx) > .01 or abs(vy) > .01):
                    for f in (1.0, 0.6, 0.35, 0.):
                        if f == 0. or not footprint_hit(occ, px, py, pyaw, vx * f, vy * f, wz, 0.5, under):
                            if f < 1.: why = '离障碍近，减速' if f > 0 else '前方挤不过去，只转不走'
                            vx, vy = vx * f, vy * f; break
                    if footprint_hit(occ, px, py, pyaw, 0., 0., wz, 0.5, under): wz *= 0.3
                # Go2 低于约 0.1 m/s 基本原地踏步：要么不动，要么至少 0.12 m/s
                sp = math.hypot(vx, vy)
                if 0.02 < sp < MIN_V:
                    k = MIN_V / sp
                    if not footprint_hit(occ, px, py, pyaw, vx * k, vy * k, wz, 0.4, under) if occ is not None else True: vx, vy = vx * k, vy * k
                    else: vx = vy = 0.
                if 0.05 < abs(wz) < MIN_WZ and math.hypot(vx, vy) < 0.05: wz = math.copysign(MIN_WZ, wz)   # 原地转向低于死区就不会转
                # 被挡超过 1.2 s，或者“在发指令却没动” 2 s → 启动脱困
                trying = math.hypot(vx, vy) > .05 or abs(wz) > .1
                hist.append((now, px, py, pyaw, trying)); hist = [h for h in hist if now - h[0] <= 2.6]
                no_progress = now - t0 > 3 and hist[0][0] <= now - 2.5 and all(h[4] for h in hist) and \
                              math.hypot(px - hist[0][1], py - hist[0][2]) < .03 and abs(pyaw - hist[0][3]) < .05
                if math.hypot(vx, vy) < .05 and not P['fail'] and abs(wz) < .1: P['blocked_since'] = P.get('blocked_since') or now
                elif not no_progress: P['blocked_since'] = None
                if (P.get('blocked_since') and now - P['blocked_since'] > 1.2) or no_progress:
                    P['recoveries'] = P.get('recoveries', 0) + 1
                    if P['recoveries'] > 4: msg = '多次脱困仍走不动（可能被机身自带避障拦下）'; break
                    # 依次尝试：后退 0.4 m、左移、右移、斜后退
                    opts = [((-0.25, 0.), '卡住了，后退倒出来'), ((0., 0.25), '卡住了，向左挪'), ((0., -0.25), '卡住了，向右挪'),
                            ((-0.2, 0.15), '卡住了，左后方退'), ((-0.2, -0.15), '卡住了，右后方退')]
                    for v, w in opts:
                        if occ is None or not footprint_hit(occ, px, py, pyaw, v[0], v[1], 0., 1.5, under):
                            P['rec'] = {'v': v, 'why': w, 'x0': px, 'y0': py, 'dist': 0.4, 'until': now + 3.5}; vx, vy, wz = v[0], v[1], 0.; why = w; break
                    else:
                        P['rec'] = {'v': (-0.2, 0.), 'why': '四周都很近，慢慢后退', 'x0': px, 'y0': py, 'dist': 0.25, 'until': now + 2.5}
                        vx, vy, wz = -0.2, 0., 0.; why = P['rec']['why']
                    P['blocked_since'] = None; hist = []
            with lock: S['cmd'] = (vx, wz); S['cmd3'] = (vx, vy, wz); S['why'] = why
            client.Move(vx, vy, wz)
            nxt += 0.1; time.sleep(max(0., nxt - time.monotonic()))
            if time.monotonic() - nxt > 0.3: nxt = time.monotonic()
    except Exception as e: msg = '异常：' + repr(e)
    finally:
        P['run'] = False; stop_move()
        with lock: S['nav'] = 'idle'; S['msg'] = msg; S['cmd'] = (0., 0.); S['cmd3'] = (0., 0., 0.); S['why'] = ''
        print('NAV END:', msg, flush=True)

def preview(goal):
    """设目标后只规划、不动，让人先看路线。"""
    with lock: pose = S['pose']
    if pose is None: return
    p, note = plan_once(obstacles(), pose, goal)
    with lock:
        if S['goal'] != goal or S['nav'] == 'running': return
        if p is None: S['path'] = []; S['msg'] = '预览：找不到可通行路径（' + note + '）'
        else: S['path'] = p[::3] + [p[-1]]; S['msg'] = f'预览：路线约 {len(p) * RES:.1f} m' + (f'（{note}）' if note else '') + '，确认后点“出发”'

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Go2 点图导航</title>
<style>body{margin:0;font:14px system-ui;background:#0d1117;color:#ddd;display:flex;height:100vh}
#side{flex:none;width:300px;padding:14px;box-sizing:border-box;background:#161b22}button{font-size:15px;padding:8px 12px;margin:3px 0;width:100%;border-radius:6px;border:1px solid #444;background:#21262d;color:#ddd;cursor:pointer}
#go{background:#1f6f3f}#stop{background:#a32020;font-size:20px;padding:14px}canvas{flex:1;min-width:0;height:100vh;cursor:crosshair}small{color:#888}.row{margin:10px 0}label{display:block;margin:6px 0}</style>
<div id="side"><h3 style="margin:4px 0">Go2 点图导航</h3><small>左键点地图设目标 · 滚轮缩放 · 右键拖动平移</small>
<div class="row" id="info">连接中…</div>
<label><input type="checkbox" id="mapping" checked> 持续建图（累加雷达）</label>
<button id="clear">清空地图</button><label>避让半径 <input type="range" id="rad" min="0.15" max="0.40" step="0.01" value="0.22"> <b id="radv">0.22</b> m</label><small>机身半宽约 0.16 m；越小越敢钻窄缝</small><label>最高速度 <input type="range" id="spd" min="0.1" max="0.8" step="0.05" value="0.5"> <b id="spdv">0.50</b> m/s</label>
<div class="row" id="goal">目标：未设置</div>
<button id="go">出发</button><button id="stop">停止 (空格)</button>
<div class="row" id="nav"></div>
<small>先用遥控器带狗把试验台走一圈建图；白=障碍，灰=不可进入区，暗灰=尽量远离区，蓝=规划路线，绿星=目标。</small></div>
<canvas id="c"></canvas><script>
const c=document.getElementById('c'),g=c.getContext('2d');let st=null,goal=null,scale=60,cx=0,cy=0,follow=true,drag=null;
function fit(){c.width=c.clientWidth;c.height=c.clientHeight}addEventListener('resize',fit);fit();
const W2S=(x,y)=>[c.width/2+(-(y-cy))*scale,c.height/2-(x-cx)*scale];      // 屏幕上方 = odom +x
const S2W=(u,v)=>[cx+(c.height/2-v)/scale,cy-(u-c.width/2)/scale];
c.onwheel=e=>{e.preventDefault();scale*=e.deltaY<0?1.15:1/1.15;scale=Math.max(10,Math.min(300,scale))};
c.oncontextmenu=e=>e.preventDefault();
c.onmousedown=e=>{if(e.button===2){drag=[e.clientX,e.clientY,cx,cy];follow=false}else if(e.button===0){const r=c.getBoundingClientRect();goal=S2W(e.clientX-r.left,e.clientY-r.top);fetch('/goal',{method:'POST',body:JSON.stringify(goal)})}};
onmousemove=e=>{if(drag){cx=drag[2]+(e.clientY-drag[1])/scale;cy=drag[3]+(e.clientX-drag[0])/scale}};onmouseup=()=>drag=null;
const post=(p,b)=>fetch(p,{method:'POST',body:JSON.stringify(b||{})}).then(r=>r.json()).then(d=>{if(d.error)alert(d.error)});
document.getElementById('go').onclick=()=>post('/go');document.getElementById('stop').onclick=()=>post('/stop');
onkeydown=e=>{if(e.code==='Space'){e.preventDefault();post('/stop')}};
document.getElementById('clear').onclick=()=>{if(confirm('清空累积地图？'))post('/clear')};
const rad=document.getElementById('rad');rad.oninput=()=>document.getElementById('radv').textContent=(+rad.value).toFixed(2);rad.onchange=()=>post('/radius',{r:+rad.value});const spd=document.getElementById('spd');spd.oninput=()=>document.getElementById('spdv').textContent=(+spd.value).toFixed(2);spd.onchange=()=>post('/speed',{v:+spd.value});
document.getElementById('mapping').onchange=e=>post('/mapping',{on:e.target.checked});
async function poll(){try{st=await (await fetch('/state')).json()}catch{st=null}setTimeout(poll,300)}poll();
function draw(){if(c.width!==c.clientWidth||c.height!==c.clientHeight)fit();g.fillStyle='#0d1117';g.fillRect(0,0,c.width,c.height);
 if(st&&st.pose&&follow){cx=st.pose[0];cy=st.pose[1]}
 g.strokeStyle='#1c2330';g.lineWidth=1;const [x0,y0]=S2W(0,c.height),[x1,y1]=S2W(c.width,0);
 for(let x=Math.floor(x0);x<=x1;x++){const a=W2S(x,y0),b=W2S(x,y1);g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()}
 for(let y=Math.floor(y1);y<=y0;y++){const a=W2S(x0,y),b=W2S(x1,y);g.beginPath();g.moveTo(...a);g.lineTo(...b);g.stroke()}
 if(st){const s=Math.max(1,st.res*scale),C=k=>[-st.half+(Math.floor(k/st.N)+.5)*st.res,-st.half+(k%st.N+.5)*st.res];
  g.fillStyle='#1f2633';for(const k of st.near){const p=W2S(...C(k));g.fillRect(p[0]-s/2,p[1]-s/2,s,s)}
  g.fillStyle='#3a4150';for(const k of st.infl){const p=W2S(...C(k));g.fillRect(p[0]-s/2,p[1]-s/2,s,s)}
  g.fillStyle='#f0f0f0';for(const k of st.occ){const p=W2S(...C(k));g.fillRect(p[0]-s/2,p[1]-s/2,s,s)}
  g.fillStyle='#ffb340';for(const k of st.live){const p=W2S(...C(k));g.fillRect(p[0]-1.5,p[1]-1.5,3,3)}
  if(st.path.length){g.strokeStyle='#3fa9ff';g.lineWidth=3;g.beginPath();st.path.forEach((q,i)=>{const p=W2S(...q);i?g.lineTo(...p):g.moveTo(...p)});g.stroke()}
  if(st.pose){const [x,y,,yaw]=st.pose,p=W2S(x,y),q=W2S(x+.45*Math.cos(yaw),y+.45*Math.sin(yaw));
   g.fillStyle='#ff5555';g.beginPath();g.arc(p[0],p[1],Math.max(5,.25*scale),0,7);g.fill();g.strokeStyle='#fff';g.lineWidth=3;g.beginPath();g.moveTo(...p);g.lineTo(...q);g.stroke()}
  const gg=st.goal||goal;if(gg){const p=W2S(...gg);g.fillStyle='#3fdc6a';g.font='28px sans-serif';g.fillText('★',p[0]-11,p[1]+10)}
  document.getElementById('info').innerHTML=st.pose?`位置 (${st.pose[0].toFixed(2)}, ${st.pose[1].toFixed(2)}) m · 朝向 ${(st.pose[3]*57.3).toFixed(0)}°<br>点云 ${st.src} · 延迟 ${st.cloud_age.toFixed(2)} s · 地图障碍格 ${st.occ_count}<br>扫描匹配吻合度 ${st.match.score} · 累计校正 ${st.match.shift_cm} cm / ${st.match.rot_deg}°`:'没有状态数据';
  document.getElementById('goal').textContent=st.goal?`目标 (${st.goal[0].toFixed(2)}, ${st.goal[1].toFixed(2)}) · 距离 ${st.dist.toFixed(2)} m`:'目标：未设置';
  document.getElementById('nav').innerHTML=st.nav==='running'?`<b style="color:#3fdc6a">导航中</b> vx=${st.cmd[0].toFixed(2)} vy=${(st.cmd3||[0,0])[1].toFixed(2)} wz=${st.cmd[1].toFixed(2)}${st.why?'<br><span style="color:#ffb340">'+st.why+'</span>':''}`:(st.msg?'上次结果：'+st.msg:'');}
 g.fillStyle='#888';g.font='12px sans-serif';g.fillText('↑ 狗开机时的正前方 (odom +x) · 网格 1 m',10,c.height-10);requestAnimationFrame(draw)}draw();
</script></html>'''

MAPC = {}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype='application/json; charset=utf-8'):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == '/': return self.send(200, PAGE.encode(), 'text/html; charset=utf-8')
        if self.path == '/state':
            now = time.monotonic()
            with lock:
                pose = S['pose']; st_match = dict(S['match']); live = np.concatenate([ij for _, ij in S['recent']]) if S['recent'] else np.zeros((0, 2), int)
                st = {k: S.get(k, '') for k in ('goal', 'nav', 'msg', 'path', 'cmd', 'cmd3', 'why')}; st['cloud_age'] = now - S['t_cloud']
            # 地图层最多每 1 s 重算一次，用格子编号（整数）传，体积小、算得快
            if now - MAPC.get('t', 0) > 1.0:
                with lock: occ = S['L'] >= OCC_TH
                blocked, near = plan_maps(occ)
                MAPC.update(t=now, occ=np.flatnonzero(occ).tolist(), infl=np.flatnonzero(blocked & ~occ).tolist(),
                            near=np.flatnonzero(near).tolist(), n=int(occ.sum()))
            live = np.unique(live[:, 0] * N + live[:, 1]).tolist() if len(live) else []
            st.update(src=('狗上压缩包' if now - UDP['t'] < 1.0 else 'DDS 原始点云'), udp_lost=UDP['lost'], udp_n=UDP['n'], match=st_match, res=RES, half=HALF, N=N, pose=pose, occ=MAPC['occ'], infl=MAPC['infl'], near=MAPC['near'],
                      radius=a.radius, occ_count=MAPC['n'], live=live,
                      dist=math.hypot(st['goal'][0] - pose[0], st['goal'][1] - pose[1]) if st['goal'] and pose else 0)
            return self.send(200, st)
        self.send(404, {'error': 'not found'})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0)) or 0) or b'{}')
        with lock:
            if self.path == '/stop':
                S['nav'] = 'stopping' if S['nav'] == 'running' else 'idle'
                threading.Thread(target=stop_move, daemon=True).start(); return self.send(200, {'ok': True})
            if self.path == '/goal':
                x, y = float(body[0]), float(body[1])
                if not (abs(x) < HALF - .5 and abs(y) < HALF - .5): return self.send(200, {'error': '目标超出地图范围'})
                S['goal'] = (x, y); S['path'] = []; S['msg'] = ''
                threading.Thread(target=preview, args=((x, y),), daemon=True).start(); return self.send(200, {'ok': True})
            if self.path == '/go':
                if S['nav'] == 'running': return self.send(200, {'error': '已经在导航'})
                if not S['goal']: return self.send(200, {'error': '先在地图上点一个目标'})
                if S['pose'] is None: return self.send(200, {'error': '没有狗的状态数据'})
                if math.hypot(S['goal'][0] - S['pose'][0], S['goal'][1] - S['pose'][1]) > 8: return self.send(200, {'error': '目标离狗超过 8 m'})
                S['nav'] = 'running'; S['msg'] = ''; threading.Thread(target=navigate, args=(S['goal'],), daemon=True).start()
                return self.send(200, {'ok': True})
            if self.path == '/radius':
                v = float(body.get('r', a.radius))
                if not 0.15 <= v <= 0.40: return self.send(200, {'error': '余量需在 0.15–0.40 m'})
                a.radius = v
                if S['goal'] and S['nav'] != 'running': threading.Thread(target=preview, args=(S['goal'],), daemon=True).start()
                return self.send(200, {'ok': True})
            if self.path == '/speed':
                v = float(body.get('v', a.max_vx))
                if not 0.1 <= v <= 0.8: return self.send(200, {'error': '速度需在 0.1–0.8 m/s'})
                a.max_vx = v; a.max_yaw = min(1.2, 0.6 + v); return self.send(200, {'ok': True})
            if self.path == '/clear': S['L'][:] = 0; LF['f'] = None; return self.send(200, {'ok': True})
            if self.path == '/mapping': S['mapping'] = bool(body.get('on')); return self.send(200, {'ok': True})
        self.send(404, {'error': 'not found'})

print(f'打开 http://localhost:{a.port}', flush=True)
try: ThreadingHTTPServer(('0.0.0.0', a.port), H).serve_forever()
finally: stop_move()
