"""运行在狗上：把去畸变点云压成导航要用的 2D 障碍点，用 UDP 小包发给电脑。

原始 rt/utlidar/cloud_deskewed 每帧约 360 KB，走 Wi-Fi 要拆成几百个包，丢一个整帧作废。
这里只保留：离地 0.08–0.70 m、5 m 内、不在机身矩形内的点，按 5 cm 格子去重，每帧通常只有几 KB。
包格式（小端）：b'G2SC' u32 seq | f32 odom_x odom_y odom_z yaw body_h | f64 t | u16 n | n × (i16 x_cm, i16 y_cm)
不发任何运动指令。电脑地址：命令行第 1 个参数，或环境变量 GO2_PC_IP；都没有时读 /etc/go2-network/settings.json 的 allowed_computer_ip。
需要狗上的 python3 有 numpy、cyclonedds，以及 unitree_sdk2py 的 idl 消息定义（默认在 /opt/go2-relay，可用 GO2_IDL_PATH 改）。
"""
import json, math, os, socket, struct, sys, threading, time
os.environ.setdefault('CYCLONEDDS_URI', 'file:///unitree/etc/cyclonedds_noshm.xml')
sys.path.insert(0, os.environ.get('GO2_IDL_PATH', '/opt/go2-relay'))
import numpy as np
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.core import Qos, Policy
from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

PORT = 9870; RES = 0.05; MAXN = 3000
def pc_ip():
    if len(sys.argv) > 1: return sys.argv[1]
    if os.environ.get('GO2_PC_IP'): return os.environ['GO2_PC_IP']
    try: return json.load(open('/etc/go2-network/settings.json'))['allowed_computer_ip']
    except Exception: return None

dp = DomainParticipant(0); qos = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)
r_state = DataReader(dp, Topic(dp, 'rt/sportmodestate', SportModeState_), qos=qos)
r_cloud = DataReader(dp, Topic(dp, 'rt/utlidar/cloud_deskewed', PointCloud2_), qos=qos)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
pose = None; seq = 0; sent = 0; t_log = time.time(); ip = pc_ip(); t_ip = time.time()
while True:
    for m in r_state.take(N=4):
        pose = (m.position[0], m.position[1], m.position[2], m.imu_state.rpy[2], m.body_height)
    msgs = r_cloud.take(N=2)
    if not msgs or pose is None: time.sleep(0.01); continue
    m = msgs[-1]
    if m.header.frame_id != 'odom': continue
    n = m.width * m.height; ps = m.point_step; off = {f.name: f.offset for f in m.fields}
    buf = np.frombuffer(bytes(m.data), dtype=np.uint8)[:n * ps].reshape(n, ps)
    xyz = np.stack([buf[:, off[c]:off[c] + 4].copy().view('<f4')[:, 0] for c in 'xyz'], 1)
    xyz = xyz[np.isfinite(xyz).all(1)]
    px, py, pz, yaw, bh = pose
    h = xyz[:, 2] - (pz - max(bh, 0.25))
    xyz = xyz[(h > 0.08) & (h < 0.70)]
    dx, dy = xyz[:, 0] - px, xyz[:, 1] - py; c, s = math.cos(yaw), math.sin(yaw)
    bx, by = dx * c + dy * s, -dx * s + dy * c
    keep = ~((np.abs(bx) < 0.40) & (np.abs(by) < 0.20)) & (np.hypot(dx, dy) < 5.0)
    xy = xyz[keep, :2]
    cell = np.unique(np.round(xy / RES).astype(np.int32), axis=0)
    if len(cell) > MAXN: cell = cell[np.linspace(0, len(cell) - 1, MAXN).astype(int)]
    pts = (cell * (RES * 100)).astype(np.int16)                      # 厘米
    if time.time() - t_ip > 5: ip = pc_ip(); t_ip = time.time()
    if ip:
        seq += 1
        pkt = b'G2SC' + struct.pack('<I5fdH', seq, px, py, pz, yaw, bh, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, len(pts)) + pts.tobytes()
        try: sock.sendto(pkt, (ip, PORT)); sent += 1
        except OSError: pass
    if time.time() - t_log > 30:
        print(f'sent {sent} frames to {ip}, last {len(pts)} pts {len(pkt) if ip else 0} B', flush=True); t_log = time.time()
