"""CycloneDDS 网络配置：只用指定网卡、关闭组播、单播直连狗（适合 Wi-Fi / 校园网等不允许组播的网络）。

unitree_sdk2py 的 ChannelFactoryInitialize 会用 channel.ChannelConfigHasInterface 作为域配置模板，
这里在初始化前替换它。不修改 SDK 文件。
"""
import ipaddress
import re


def template(interface, peer, port=7650):
    if not re.fullmatch(r'[A-Za-z0-9_.:-]+', interface) or interface == 'lo':
        raise ValueError('网卡名无效：' + interface)
    address = ipaddress.IPv4Address(peer)
    return ('<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name="' + interface +
            '"/></Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex>'
            '<Peers><Peer Address="' + str(address) + ':' + str(port) + '"/></Peers></Discovery>'
            # 一帧去畸变点云约 360 KB，接收缓冲太小会整帧丢失
            '<Internal><SocketReceiveBufferSize min="8MB"/></Internal></Domain></CycloneDDS>')


def configure(channel, interface, peer):
    channel.ChannelConfigHasInterface = template(interface, peer)
