import cv2
import time
import threading
import queue
from datetime import datetime
import os
import json
import platform

class CameraManager:
    def __init__(self, camera_id=0, output_dir="captured_frames", config_file=None):
        self.camera_id = camera_id
        self.cap = None
        self.is_running = False
        self.output_dir = output_dir
        self.frame_count = 0
        self.start_time = None
        self.frame_queue = queue.Queue(maxsize=10)
        self.latest_frame = None
        self.callbacks = []
        self.system = platform.system()  # 检测操作系统
        
        # 默认配置
        self.config = {
            "resolution": [640, 480],
            "fps": 30,
            "auto_save_interval": 0,
            "display": True,
            "backend": "auto"  # 后端选择，auto 会尝试多个后端
        }
        
        # 加载配置文件（如果提供）
        if config_file and os.path.exists(config_file):
            self.load_config(config_file)
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def load_config(self, config_file):
        """加载配置文件"""
        try:
            with open(config_file, 'r') as f:
                user_config = json.load(f)
                self.config.update(user_config)
            print(f"配置文件加载成功: {config_file}")
        except Exception as e:
            print(f"加载配置文件失败: {e}")
    
    def initialize_camera(self):
        """初始化摄像头"""
        try:
            # 使用 OpenCV 的 VideoCapture
            self.cap = cv2.VideoCapture(self.camera_id)

            # 检查摄像头是否成功打开
            if not self.cap.isOpened():
                print(f"错误：无法打开摄像头 {self.camera_id}")
                return False
            
            # 设置摄像头参数
            width, height = self.config["resolution"]
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, self.config["fps"])
            
            # 测试读取一帧
            ret, test_frame = self.cap.read()
            if not ret:
                print("摄像头可以打开但无法读取帧")
                return False
            
            print(f"摄像头初始化成功 - 分辨率: {width}x{height}, FPS: {self.config['fps']}")
            return True
            
        except Exception as e:
            print(f"初始化摄像头时出错: {e}")
            return False
    
    def start_capture(self):
        """开始捕获视频"""
        if not self.initialize_camera():
            return False
        
        self.is_running = True
        self.start_time = time.time()
        self.frame_count = 0
        
        # 启动帧捕获线程
        self.capture_thread = threading.Thread(target=self._capture_worker)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        
        print("摄像头捕获已启动")
        return True
    
    def _capture_worker(self):
        """帧捕获工作线程"""
        consecutive_failures = 0
        max_failures = 10
        
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    self.latest_frame = frame
                    self.frame_count += 1
                    consecutive_failures = 0  # 重置失败计数
                    
                    # 执行所有回调函数
                    for callback in self.callbacks:
                        try:
                            callback(frame, self.frame_count)
                        except Exception as e:
                            print(f"回调函数执行错误: {e}")
                    
                    # 自动保存逻辑
                    if (self.config["auto_save_interval"] > 0 and 
                        self.frame_count % self.config["auto_save_interval"] == 0):
                        self.save_frame(frame)
                        
                else:
                    consecutive_failures += 1
                    print(f"无法读取帧 ({consecutive_failures}/{max_failures})")
                    
                    if consecutive_failures >= max_failures:
                        print("连续读取失败，尝试重新连接...")

                        if not self._reconnect_camera():
                            break
                        consecutive_failures = 0
                    time.sleep(0.1)
                    
            except Exception as e:
                print(f"捕获帧时出错: {e}")
                consecutive_failures += 1
                time.sleep(0.1)
    
    def _reconnect_camera(self):
        """重新连接摄像头"""
        self.cleanup_camera()
        time.sleep(2)  # 等待2秒
        
        for i in range(3):  # 重试3次
            print(f"重新连接尝试 {i+1}/3")
            if self.initialize_camera():
                print("摄像头重新连接成功")
                return True
            time.sleep(1)
        
        print("无法重新连接摄像头")
        return False
    
    def get_latest_frame(self):
        """获取最新帧"""
        return self.latest_frame
    
    def register_callback(self, callback_func):
        """注册回调函数，每帧都会调用"""
        self.callbacks.append(callback_func)
        print(f"已注册回调函数，当前共有 {len(self.callbacks)} 个回调")
    
    def unregister_callback(self, callback_func):
        """取消注册回调函数"""
        if callback_func in self.callbacks:
            self.callbacks.remove(callback_func)
            print(f"已取消注册回调函数，剩余 {len(self.callbacks)} 个回调")
    
    def save_frame(self, frame=None):
        """保存当前帧"""
        if frame is None:
            frame = self.latest_frame
        
        if frame is None:
            print("没有可用的帧进行保存")
            return False
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"frame_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)

        print(f"尝试保存到: {filepath}")
        
        try:
            cv2.imwrite(filepath, frame)
            print(f"帧已保存: {filename}")
            return True
        except Exception as e:
            print(f"保存帧失败: {e}")
            return False
    
    def display_frame(self, frame=None, window_name="Camera Feed"):
        """显示帧（在主线程中调用）"""
        if frame is None:
            frame = self.latest_frame
        
        if frame is not None and self.config["display"]:
            cv2.imshow(window_name, frame)
            return cv2.waitKey(1) & 0xFF
        return None
    
    def get_stats(self):
        """获取运行统计"""
        if self.start_time:
            duration = time.time() - self.start_time
            return {
                "运行时间": f"{duration:.2f} 秒",
                "总帧数": self.frame_count,
                "平均FPS": f"{self.frame_count/duration:.2f}" if duration > 0 else "0"
            }
        return {}
    
    def stop_capture(self):
        """停止捕获"""
        print("正在停止摄像头捕获...")
        self.is_running = False
        
        if hasattr(self, 'capture_thread'):
            self.capture_thread.join(timeout=2.0)
        
        self.cleanup_camera()
        
        # 显示统计信息
        stats = self.get_stats()
        if stats:
            print("\n捕获统计:")
            for key, value in stats.items():
                print(f"{key}: {value}")
    
    def cleanup_camera(self):
        """清理摄像头资源"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

