import time
import requests
import cv2
import speech_recognition as sr
import threading
from queue import Queue
from camera import CameraManager

# 服务端的 URL
SERVER_URL = "http://localhost:8000/process"

# 语音识别队列和状态标志
speech_queue = Queue()
is_listening = False

def frame_callback(frame, frame_count):
    """帧处理回调"""
    if frame_count % 50 == 0:
        print(f"已处理 {frame_count} 帧 - 分辨率: {frame.shape[1]}x{frame.shape[0]}")

def send_image_and_audio_to_server(frame, text_command):
    """将图像数据和语音转文字发送到服务端"""
    # 处理图像
    _, img_encoded = cv2.imencode('.jpg', frame)
    image_data = img_encoded.tobytes()

    try:
        files = {'image': ('frame.jpg', image_data, 'image/jpeg')}
        data = {'text': text_command}
        
        response = requests.post(SERVER_URL, files=files, data=data)

        if response.status_code == 200:
            result = response.json()
            if "status" in result and result["status"] == "success":
                print(f"成功处理图像：{result['prediction']}")
            else:
                print(f"错误：{result.get('error', '未知错误')}")
        else:
            print(f"请求失败，状态码: {response.status_code}")
    except Exception as e:
        print(f"发送请求时出错: {e}")

def speech_recognition_worker():
    """语音识别工作线程"""
    global is_listening
    
    recognizer = sr.Recognizer()
    mic = sr.Microphone(device_index=3)
    
    # 一次性设置麦克风
    with mic as source:
        recognizer.adjust_for_ambient_noise(source)
    
    while True:
        # 等待开始监听的信号
        if not is_listening:
            time.sleep(0.1)
            continue
            
        try:
            print("正在聆听...（5秒超时）")
            with mic as source:
                # 设置超时，避免无限期等待
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            # 识别语音
            text = recognizer.recognize_google(audio, language="zh-CN")
            print(f"识别到的语音: {text}")
            
            # 将识别结果放入队列
            speech_queue.put(text)
            
            # 识别完成后停止监听，等待下一次按键
            is_listening = False
            
        except sr.WaitTimeoutError:
            print("聆听超时，停止监听")
            is_listening = False
        except sr.UnknownValueError:
            print("无法识别语音")
            is_listening = False
        except sr.RequestError as e:
            print(f"语音识别请求失败: {e}")
            is_listening = False
        except Exception as e:
            print(f"语音识别出错: {e}")
            is_listening = False

def start_speech_recognition():
    """开始语音识别"""
    global is_listening
    if not is_listening:
        is_listening = True
        print("语音识别已启动...")
        return True
    return False

def main():
    global is_listening
    
    print("=== 摄像头与语音识别演示 ===")
    
    # 列出所有麦克风设备
    for index, name in enumerate(sr.Microphone.list_microphone_names()):
        print(f"{index}: {name}")

    # 启动语音识别线程
    speech_thread = threading.Thread(target=speech_recognition_worker, daemon=True)
    speech_thread.start()
    print("语音识别线程已启动")

    # 创建摄像头实例
    camera = CameraManager(
        camera_id=0,
        output_dir="TestInput",
        config_file="camera_config.json"
    )
    
    # 启动摄像头
    if camera.start_capture():
        print("摄像头启动成功!")
        print("操作说明: 按 'q' 退出, 按 's' 开始语音识别, 按 'p' 显示状态")
        
        last_speech_text = ""
        
        try:
            while True:
                # 显示帧并获取按键
                key = camera.display_frame()
                
                # 检查是否有新的语音识别结果
                if not speech_queue.empty():
                    last_speech_text = speech_queue.get()
                    print(f"获取到语音识别结果: {last_speech_text}")
                    
                    # 如果有识别结果，发送到服务器
                    if last_speech_text:
                        current_frame = camera.get_latest_frame()
                        if current_frame is not None:
                            send_image_and_audio_to_server(current_frame, last_speech_text)
                
                # 按键处理
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # 开始语音识别
                    if start_speech_recognition():
                        print("请开始说话...")
                    else:
                        print("语音识别正在进行中，请等待...")
                elif key == ord('p'):
                    stats = camera.get_stats()
                    print("当前状态:", stats)
                    print(f"语音识别状态: {'正在监听' if is_listening else '等待中'}")
                    if last_speech_text:
                        print(f"上次识别结果: {last_speech_text}")
                
                # 减少CPU使用
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            camera.stop_capture()
            is_listening = False
    else:
        print("摄像头启动失败")

if __name__ == "__main__":
    main()