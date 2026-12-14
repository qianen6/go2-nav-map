"""Go2 低速避障走到目标点（Wi-Fi，经狗上中继）。

目标点用“出发时机身坐标”给：--goal 2.0 0 表示正前方 2 m；--goal 2 0.5 表示前方 2 m、左 0.5 m。
默认只规划不动（dry-run）；加 --execute 才发 Move。任何异常/数据过期/超时/Ctrl-C 都发 StopMove。
"""
import argparse, heapq, json, math, os, struct, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dds_net import configure
from unitree_sdk2py.core import channel
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--goal', nargs=2, type=float, required=True, metavar=('FWD', 'LEFT'))
ap.add_argument('--execute', action='store_true')
ap.add_argument('--iface', default=os.environ.get('GO2_IFACE', 'wlan0'), help='电脑上连到狗的网卡名（WSL 里用 ip addr 查）')
ap.add_argument('--peer', default=os.environ.get('GO2_IP'), required=os.environ.get('GO2_IP') is None, help='狗的 IP')
ap.add_argument('--max-vx', type=float, default=0.25); ap.add_argument('--max-yaw', type=float, default=0.6)
ap.add_argument('--radius', type=float, default=0.38, help='机身半宽+余量，用于膨胀障碍')
ap.add_argument('--timeout', type=float, default=90); ap.add_argument('--dry-seconds', type=float, default=6)
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs'))
a = ap.parse_args()
if not (0 < math.hypot(*a.goal) <= 4): sys.exit('目标距离需在 0–4 m')
a.max_vx = min(a.max_vx, 0.35); a.max_yaw = min(a.max_yaw, 0.8)

configure(channel, a.iface, a.peer)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
ChannelFactoryInitialize(1, a.iface)

RES = 0.05; HALF = 4.0; N = int(2 * HALF / RES)          # 8 m x 8 m 局部格子图，以出发点为中心
lock = threading.Lock()
S = {'pose': None, 't_pose': 0, 'clouds': [], 't_cloud': 0}

def on_state(m):
    with lock:
        S['pose'] = (m.position[0], m.position[1], m.position[2], m.imu_state.rpy[2], m.mode, m.body_height); S['t_pose'] = time.monotonic()

def on_cloud(m):
    if m.header.frame_id != 'odom': return
    n = m.width * m.height; ps = m.point_step; off = {f.name: f.offset for f in m.fields}
    buf = np.frombuffer(bytes(m.data), dtype=np.uint8)[:n * ps].reshape(n, ps)
    xyz = np.stack([buf[:, off[c]:off[c] + 4].copy().view('<f4')[:, 0] for c in 'xyz'], 1)
    xyz = xyz[np.isfinite(xyz).all(1)]
    with lock:
        t = time.monotonic(); S['clouds'] = [(tt, c) for tt, c in S['clouds'] if t - tt < 1.0] + [(t, xyz)]; S['t_cloud'] = t

subs = [ChannelSubscriber('rt/sportmodestate', SportModeState_), ChannelSubscriber('rt/utlidar/cloud_deskewed', PointCloud2_)]
subs[0].Init(on_state, 10); subs[1].Init(on_cloud, 10)

client = None
if a.execute:
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    client = SportClient(); client.SetTimeout(1.0); client.Init()

def stop(why):
    print('STOP:', why, flush=True)
    if client:
        for _ in range(3):
            try: client.StopMove(); break
            except Exception as e: print('StopMove 重试', e)

t0 = time.monotonic()
while (S['pose'] is None or not S['clouds']) and time.monotonic() - t0 < 8: time.sleep(.1)
if S['pose'] is None or not S['clouds']: sys.exit('8 秒内没收到状态或点云，检查 Wi-Fi / 中继')
x0, y0, z0, yaw0, mode, bh = S['pose']
print(f'起点 odom=({x0:.2f},{y0:.2f}) yaw={math.degrees(yaw0):.0f}° mode={mode} body_h={bh:.2f}')
gx = x0 + a.goal[0] * math.cos(yaw0) - a.goal[1] * math.sin(yaw0)
gy = y0 + a.goal[0] * math.sin(yaw0) + a.goal[1] * math.cos(yaw0)
cx, cy = (x0 + gx) / 2, (y0 + gy) / 2        # 格子图中心放在起点和目标中间
ground = z0 - max(bh, 0.25)
print(f'目标 odom=({gx:.2f},{gy:.2f})  地面估计 z={ground:.2f}')

def cell(x, y): return int((x - cx + HALF) / RES), int((y - cy + HALF) / RES)
def world(i, j): return cx - HALF + (i + .5) * RES, cy - HALF + (j + .5) * RES
r = int(math.ceil(a.radius / RES)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; DISK = (xx ** 2 + yy ** 2) <= r * r

def grids():
    with lock: pts = np.concatenate([c for _, c in S['clouds']]); px, py = S['pose'][:2]
    h = pts[:, 2] - ground
    pts = pts[(h > 0.08) & (h < 0.70)]                               # 去地面、去头顶
    d = np.hypot(pts[:, 0] - px, pts[:, 1] - py); pts = pts[d > 0.30]  # 去掉机身/腿自身的点
    occ = np.zeros((N, N), bool)
    ij = ((pts[:, :2] - [cx - HALF, cy - HALF]) / RES).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij < N).all(1)]; occ[ij[:, 0], ij[:, 1]] = True
    inf = np.zeros_like(occ)
    for i, j in np.argwhere(occ):
        i0, i1, j0, j1 = max(i - r, 0), min(i + r + 1, N), max(j - r, 0), min(j + r + 1, N)
        inf[i0:i1, j0:j1] |= DISK[i0 - i + r:i1 - i + r, j0 - j + r:j1 - j + r]
    return occ, inf, pts

def astar(inf, s, g):
    if not (0 <= g[0] < N and 0 <= g[1] < N): return None
    blocked = inf.copy(); blocked[max(s[0]-r,0):s[0]+r+1, max(s[1]-r,0):s[1]+r+1] = False  # 允许从当前格出发
    if blocked[g]: return None
    openq = [(0, s)]; came = {s: None}; cost = {s: 0}
    nb = [(1,0,1),(-1,0,1),(0,1,1),(0,-1,1),(1,1,1.414),(1,-1,1.414),(-1,1,1.414),(-1,-1,1.414)]
    while openq:
        _, u = heapq.heappop(openq)
        if u == g:
            path = []
            while u: path.append(u); u = came[u]
            return path[::-1]
        for di, dj, c in nb:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < N and 0 <= v[1] < N) or blocked[v]: continue
            nc = cost[u] + c
            if nc < cost.get(v, 1e18):
                cost[v] = nc; came[v] = u; heapq.heappush(openq, (nc + math.hypot(g[0]-v[0], g[1]-v[1]), v))
    return None

os.makedirs(a.out, exist_ok=True); run = os.path.join(a.out, time.strftime('%Y%m%d-%H%M%S') + ('-exec' if a.execute else '-dry'))
os.makedirs(run); log = open(os.path.join(run, 'log.jsonl'), 'w')
def snapshot(occ, inf, path, tag):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(6, 6)); ext = [cx - HALF, cx + HALF, cy - HALF, cy + HALF]
    ax.imshow((inf.astype(int) + occ).T, origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=2)
    if path: p = np.array([world(*c) for c in path]); ax.plot(p[:, 0], p[:, 1], 'b-', lw=2, label='规划路径')
    px, py, _, pyaw = S['pose'][:4]
    ax.plot(px, py, 'ro'); ax.arrow(px, py, .3 * math.cos(pyaw), .3 * math.sin(pyaw), color='r', width=.02)
    ax.plot(gx, gy, 'g*', ms=16); ax.set_title(tag); ax.set_aspect('equal')
    f.savefig(os.path.join(run, tag + '.png'), dpi=90); plt.close(f)

status = 'TIMEOUT'; hist = []; last_plan = 0; path = None; t_start = time.monotonic(); dry_end = t_start + a.dry_seconds
try:
    while True:
        now = time.monotonic()
        if now - t_start > a.timeout: status = 'TIMEOUT'; break
        if not a.execute and now > dry_end: status = 'DRY_RUN_DONE'; break
        with lock: pose = S['pose']; age_p = now - S['t_pose']; age_c = now - S['t_cloud']
        if age_p > 0.4 or age_c > 0.6: status = f'数据过期 state {age_p:.2f}s cloud {age_c:.2f}s'; break
        px, py, _, pyaw = pose[:4]
        dist = math.hypot(gx - px, gy - py)
        if dist < 0.15: status = 'REACHED'; break
        if now - last_plan > 0.3:
            occ, inf, _ = grids(); path = astar(inf, cell(px, py), cell(gx, gy)); last_plan = now
            if path is None: status = '找不到可通行路径（目标被挡或在障碍膨胀区内）'; snapshot(occ, inf, None, 'blocked'); break
        # 纯追踪：取路径上 0.45 m 外的点
        pts = [world(*c) for c in path]; tgt = pts[-1]
        for q in pts:
            if math.hypot(q[0] - px, q[1] - py) >= 0.45: tgt = q; break
        err = math.atan2(tgt[1] - py, tgt[0] - px) - pyaw; err = math.atan2(math.sin(err), math.cos(err))
        wz = max(-a.max_yaw, min(a.max_yaw, 1.5 * err))
        vx = a.max_vx * max(0.0, math.cos(err)) ** 2 * min(1.0, dist / 0.5) if abs(err) < 0.9 else 0.0
        # 近身保护：机头前 0.45 m 走廊内有障碍就不前进
        ci, cj = cell(px, py); fwd = [cell(px + s * math.cos(pyaw), py + s * math.sin(pyaw)) for s in np.arange(0.30, 0.45, RES)]
        if any(0 <= i < N and 0 <= j < N and occ[i, j] for i, j in fwd): vx = 0.0
        log.write(json.dumps({'t': round(now - t_start, 2), 'pose': [round(px, 3), round(py, 3), round(pyaw, 3)], 'dist': round(dist, 3), 'vx': round(vx, 3), 'wz': round(wz, 3)}) + '\n')
        # 卡住检测：一直在给前进/转向，但 3 s 内位置和朝向都几乎没变
        hist.append((now, px, py, pyaw, abs(vx) > 0.05 or abs(wz) > 0.1)); hist[:] = [h for h in hist if now - h[0] <= 3.0]
        if a.execute and now - t_start > 4 and hist[0][0] <= now - 2.9 and all(h[4] for h in hist) \
           and math.hypot(px - hist[0][1], py - hist[0][2]) < 0.03 and abs(pyaw - hist[0][3]) < 0.05:
            status = '卡住：持续下发运动但 3 s 内没移动（可能被机身自带避障拦下或被挡住）'; break
        if client: client.Move(vx, 0.0, wz)
        time.sleep(0.1)
except KeyboardInterrupt: status = 'Ctrl-C'
except Exception as e: status = 'ERROR ' + repr(e)
finally:
    stop(status)
    try:
        occ, inf, _ = grids(); snapshot(occ, inf, path, 'final')
    except Exception as e: print('图未保存', e)
    px, py = S['pose'][:2]
    res = {'status': status, 'goal_odom': [gx, gy], 'final_odom': [px, py], 'goal_error_m': math.hypot(gx - px, gy - py),
           'executed': a.execute, 'path_cells': len(path) if path else 0}
    json.dump(res, open(os.path.join(run, 'result.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False)); print('记录:', run)
