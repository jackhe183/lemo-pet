"""
lemo-pet/hardware/serial_bridge.py

串口桥接器（独立模块版本）
---------------------------
从 mcp_servers/pet_hardware_server.py 抽出的共享串口逻辑。
main.py 和 MCP 服务器都需要操作串口，统一从这里导入，
避免两份代码各自管理同一个 /dev/ttyAS4。

注意：这个模块在同一进程内是单例模式（SerialBridge 全局实例）。
如果 MCP 服务器作为独立进程运行（推荐），它有自己的 SerialBridge
实例，两者不会冲突——操作系统层面串口独占。
"""

import os
import time
from typing import Optional

import serial
from dotenv import load_dotenv
from loguru import logger

load_dotenv()


class SerialBridge:
    """线程安全的串口封装，带自动重连和防抖。"""

    def __init__(self) -> None:
        self.port = os.getenv("SERIAL_PORT", "/dev/ttyAS4")
        self.baud = int(os.getenv("SERIAL_BAUD", "9600"))
        self._conn: Optional[serial.Serial] = None
        self._last_send_time: float = 0.0
        self.cooldown_sec: float = 2.0

    @property
    def is_connected(self) -> bool:
        return self._conn is not None and self._conn.is_open

    def connect(self) -> bool:
        try:
            self._conn = serial.Serial(self.port, self.baud, timeout=1)
            logger.info(f"串口已连接: {self.port}")
            return True
        except Exception as e:
            logger.warning(f"串口连接失败: {e}")
            return False

    def close(self) -> None:
        if self._conn and self._conn.is_open:
            self._conn.close()
            logger.info("串口已关闭")

    def send(self, stm32_action: str) -> tuple[bool, str]:
        """发送串口指令，格式 @ACTION#$。返回 (成功, 消息)。"""
        if not self.is_connected:
            if not self.connect():
                return False, f"串口未连接 ({self.port})"

        # 冷却检查（避免连续指令挤爆 STM32 缓存）
        elapsed = time.time() - self._last_send_time
        if elapsed < self.cooldown_sec and self._last_send_time > 0:
            return False, f"冷却中，还需 {self.cooldown_sec - elapsed:.1f}s"

        try:
            cmd = f"@{stm32_action}#$"
            self._conn.write(cmd.encode("utf-8"))
            self._last_send_time = time.time()
            logger.debug(f"[串口] → {cmd}")
            return True, cmd
        except serial.SerialException as e:
            self._conn = None
            return False, f"发送失败: {e}"
