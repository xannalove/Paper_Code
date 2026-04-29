# debug_utils.py
import datetime

# DEBUG_MODE = True  # 全局调试开关
DEBUG_MODE = False  # 全局调试开关


def debug_print(*args, **kwargs):
    """统一的调试打印函数"""
    if DEBUG_MODE:
        timestamp = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[DEBUG {timestamp}]", *args, **kwargs)
