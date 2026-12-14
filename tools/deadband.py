"""测 Go2 对小速度指令的死区：会让狗原地转几下、前后各挪十几厘米。用法：python deadband.py <网卡> <狗IP>"""
import sys,time,math,os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
from dds_net import configure
from unitree_sdk2py.core import channel
IFACE,PEER=sys.argv[1],sys.argv[2]
configure(channel,IFACE,PEER)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.go2.sport.sport_client import SportClient
ChannelFactoryInitialize(1,IFACE)
st={}
def cb(m): st['yaw']=m.imu_state.rpy[2];st['pos']=list(m.position)
sub=ChannelSubscriber('rt/sportmodestate',SportModeState_);sub.Init(cb,10)
c=SportClient();c.SetTimeout(1.0);c.Init();time.sleep(1)
def run(vx,wz,T=1.5):
    y0=st['yaw'];p0=st['pos'][:2];t=time.time()
    while time.time()-t<T:c.Move(vx,0,wz);time.sleep(0.1)
    c.StopMove();time.sleep(0.8)
    dy=math.degrees(math.atan2(math.sin(st['yaw']-y0),math.cos(st['yaw']-y0)));dp=math.dist(p0,st['pos'][:2])
    print(f'vx={vx:+.2f} wz={wz:+.2f} {T}s -> 转 {dy:+.1f}° (理论 {math.degrees(wz*T):+.0f}°)  移动 {dp*100:.0f} cm (理论 {abs(vx)*T*100:.0f})',flush=True)
for wz in (0.25,-0.25,0.5,-0.5,0.8,-0.8):run(0,wz)
for vx in (0.12,-0.12,0.2,-0.2):run(vx,0,1.2)
