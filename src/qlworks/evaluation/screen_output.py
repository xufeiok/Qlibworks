"""筛选流程控制台/日志双写工具。"""

from __future__ import annotations


class _Tee:
    """同时输出到终端与日志文件；终端不支持特殊字符时使用替代符。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
            except UnicodeEncodeError:
                encoding = getattr(stream, "encoding", None) or "utf-8"
                safe = data.encode(encoding, errors="replace").decode(
                    encoding, errors="replace"
                )
                stream.write(safe)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()
