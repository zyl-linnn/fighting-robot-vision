#!/usr/bin/env python3

import sys
import time
import glob
import os
import cv2
import numpy as np
from periphery import Serial, SerialError
import torch

# 将 yolov5 源码加入路径
sys.path.insert(0, '/root/yolov5')
from models.common import DetectMultiBackend
from utils.general import non_max_suppression
from utils.augmentations import letterbox

# —— 参数配置 —— #
SERIAL_BAUD          = 9600
CAM_WIDTH            = 1920
CAM_HEIGHT           = 1080
MODEL_INPUT_SIZE     = (640, 640)

CMD_ROTATE_LEFT      = "zuozhuan"
CMD_ROTATE_RIGHT     = "youzhuan"
CMD_FORWARD          = "qianjin"
CMD_GRASP            = "dongzuo6"
CMD_RELEASE          = "dongzuo5"
CMD_CIRCLE_LEFT      = "zuopingyi"   # 左平移一步，用于绕圈

SEARCH_TIMEOUT       = 300
DETECT_INTERVAL      = 0.5   # 减少检测间隔，加快对准速度
CENTER_TOLERANCE     = 80
ALIGN_THRESHOLD      = 200
GRASP_TRIGGER_AREA   = 280000
WHITE_TRIGGER_AREA   = 140000
FORWARD_AFTER_DETECT = 4
SMOOTH_FRAMES        = 0
CIRCLE_LOOPS         = 30
CONF_THRESHOLD_WHITE = 0.7  # 白块检测置信度阈值

WHITE_CLASS          = 0
WHITE_FORWARD_COUNT  = 10

def send_cmd(ser, cmd):
    ser.write((cmd + "\n").encode())
    time.sleep(0.5)  # 缩短命令间基本延时

def align(ser, off):
    """
    根据偏移量分步快速对准
    """
    # 计算旋转步数：最少1步，最多5步
    steps = min(max(abs(off) // CENTER_TOLERANCE, 1), 5)
    cmd = CMD_ROTATE_LEFT if off < 0 else CMD_ROTATE_RIGHT
    for _ in range(steps):
        send_cmd(ser, cmd)
    time.sleep(DETECT_INTERVAL)

def find_serial_port():
    for d in glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"):
        try:
            s = Serial(d, SERIAL_BAUD)
            s.close()
            return d
        except SerialError:
            pass
    return None

def find_camera():
    for d in glob.glob("/dev/video*"):
        cap = cv2.VideoCapture(d)
        if cap.isOpened():
            return cap, d
        cap.release()
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            return cap, i
        cap.release()
    return None, None

def detect_yolo(frame, model, conf=0.3):
    img, ratio, pad = letterbox(frame, MODEL_INPUT_SIZE, stride=32, auto=True)
    r = float(ratio[0]); dw, dh = map(float, pad)
    img = img[:, :, ::-1].transpose(2,0,1)
    img = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0)/255.0
    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, conf, 0.5)[0]
    dets = []
    if pred is not None:
        for *b, score, cls in pred.cpu().numpy():
            x1 = int((b[0]-dw)/r); y1 = int((b[1]-dh)/r)
            x2 = int((b[2]-dw)/r); y2 = int((b[3]-dh)/r)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            area = (x2-x1)*(y2-y1)
            dets.append({
                'class': int(cls),
                'conf': float(score),
                'xyxy': [x1, y1, x2, y2],
                'area': area
            })
    return dets

def grab_latest_frame(cap, max_skip=5):
    """
    抛弃摄像头缓存中旧帧，只取最新一帧
    """
    for _ in range(max_skip):
        cap.grab()
    ret, frame = cap.read()
    return ret, frame

def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_serial_port()
    if not port:
        print("[!] 未找到串口")
        return
    ser = Serial(port, SERIAL_BAUD)

    cap, cam = find_camera()
    if not cap:
        print("[!] 摄像头打开失败")
        ser.close()
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    center_x = CAM_WIDTH // 2

    print("[*] 前30秒检测人脸(bestface.pt)")
    face_model = DetectMultiBackend('/root/bestface.pt', device='cpu')
    names_bf = ['o1', 'c1', 'm1', 'c2', 'm2', 'o2']
    bf_to_group = {0:0, 5:0, 1:1, 3:1, 2:2, 4:2}
    t0 = time.time(); face_cls = None
    while time.time() - t0 < 30:
        ret, frm = grab_latest_frame(cap)
        if not ret:
            continue
        fds = detect_yolo(frm, face_model)
        if fds:
            face_cls = int(fds[0]['class'])
            print(f"[*] bestface 检测: {names_bf[face_cls]}")
            break
    if face_cls is None:
        face_cls = 2
        print("[!] 默认 m1")
    face_group = bf_to_group[face_cls]
    print(f"[*] 初始组: {face_group}")

    mapping = {
        0: [2,4], 5: [2,4],
        1: [1,5], 3: [1,5],
        2: [0,3], 4: [0,3]
    }
    allowed = mapping[face_cls]

    block_model = DetectMultiBackend('/root/best.pt', device='cpu')
    wk_model    = DetectMultiBackend('/root/wukuaiface.pt', device='cpu')

    for color_cls in [2, 1, 3]:
        print(f"[*] 搜索颜色 {color_cls}")
        start = time.time()
        while time.time() - start < SEARCH_TIMEOUT:
            ret, frm = grab_latest_frame(cap)
            if not ret:
                time.sleep(DETECT_INTERVAL)
                continue
            dets = detect_yolo(frm, block_model)
            if any(d['class'] == color_cls for d in dets):
                break
            send_cmd(ser, CMD_ROTATE_RIGHT)
            time.sleep(DETECT_INTERVAL)

        print(f"[*] 发现颜色 {color_cls}，对准触发绕圈")
        # 快速对准阶段
        while True:
            ret, frm = grab_latest_frame(cap)
            if not ret:
                continue
            dets = detect_yolo(frm, block_model)
            tgt = [d for d in dets if d['class'] == color_cls]
            if not tgt:
                send_cmd(ser, CMD_ROTATE_RIGHT)
                time.sleep(DETECT_INTERVAL)
                continue
            x1, x2 = tgt[0]['xyxy'][0], tgt[0]['xyxy'][2]
            off = ((x1 + x2)//2) - center_x
            if tgt[0]['area'] < GRASP_TRIGGER_AREA:
                if abs(off) > CENTER_TOLERANCE:
                    align(ser, off)
                else:
                    send_cmd(ser, CMD_FORWARD)
                    time.sleep(DETECT_INTERVAL)
                continue
            break

        # 绕圈并实时检测人脸
        for _ in range(CIRCLE_LOOPS):
            send_cmd(ser, CMD_CIRCLE_LEFT)
            time.sleep(DETECT_INTERVAL)

            # 每一圈都检测人脸标签
            ret, frm = grab_latest_frame(cap)
            if not ret:
                continue
            wds = detect_yolo(frm, wk_model, conf=0.1)
            if wds:
                detected_classes = [w['class'] for w in wds]
                class_names = [names_bf[c] for c in detected_classes]
                print(f"[*] 绕圈中检测到标签: {class_names}")
            else:
                detected_classes = []
                print("[*] 绕圈中检测到标签: 无")

            # 检查是否对准物块中心
            while True:
                ret, frm = grab_latest_frame(cap)
                if not ret:
                    continue
                dets = detect_yolo(frm, block_model)
                tgt = [d for d in dets if d['class'] == color_cls]
                if not tgt:
                    break
                off = (((tgt[0]['xyxy'][0] + tgt[0]['xyxy'][2]) // 2) - center_x)
                if abs(off) <= ALIGN_THRESHOLD:
                    break
                align(ser, off)

            # 如果绕圈中检测到 allowed 的标签，则触发抓取
            if any(c in allowed for c in detected_classes):
                print("[*] 绕圈中识别到目标组，左平移三次后抓取")
                for _ in range(3):
                    send_cmd(ser, CMD_CIRCLE_LEFT)
                    while True:
                        ret, frm = grab_latest_frame(cap)
                        if not ret:
                            continue
                        dets = detect_yolo(frm, block_model)
                        tgt = [d for d in dets if d['class'] == color_cls]
                        if tgt:
                            off = (((tgt[0]['xyxy'][0] + tgt[0]['xyxy'][2]) // 2) - center_x)
                            if abs(off) > CENTER_TOLERANCE:
                                align(ser, off)
                            else:
                                break
                        else:
                            time.sleep(DETECT_INTERVAL)

                # 剩余对准与抓取逻辑保持不变
                while True:
                    ret, frm = grab_latest_frame(cap)
                    if not ret:
                        continue
                    dets = detect_yolo(frm, block_model)
                    tgt = [d for d in dets if d['class'] == color_cls]
                    if tgt:
                        off = (((tgt[0]['xyxy'][0] + tgt[0]['xyxy'][2]) // 2) - center_x)
                        if abs(off) > CENTER_TOLERANCE:
                            align(ser, off)
                        else:
                            break

                send_cmd(ser, CMD_CIRCLE_LEFT)

                while True:
                    ret, frm = grab_latest_frame(cap)
                    if not ret:
                        continue
                    dets = detect_yolo(frm, block_model)
                    tgt = [d for d in dets if d['class'] == color_cls]
                    if tgt:
                        off = (((tgt[0]['xyxy'][0] + tgt[0]['xyxy'][2]) // 2) - center_x)
                        if abs(off) > CENTER_TOLERANCE:
                            align(ser, off)
                        else:
                            break

                send_cmd(ser, CMD_ROTATE_RIGHT)
                for _ in range(6):
                    while True:
                        ret, frm = grab_latest_frame(cap)
                        if not ret:
                            continue
                        dets = detect_yolo(frm, block_model)
                        tgt = [d for d in dets if d['class'] == color_cls]
                        if tgt:
                            off = (((tgt[0]['xyxy'][0] + tgt[0]['xyxy'][2]) // 2) - center_x)
                            if abs(off) > CENTER_TOLERANCE:
                                align(ser, off)
                            else:
                                break
                    send_cmd(ser, CMD_FORWARD)
                for _ in range(FORWARD_AFTER_DETECT):
                    send_cmd(ser, CMD_FORWARD)
                    time.sleep(DETECT_INTERVAL)
                send_cmd(ser, CMD_FORWARD)
                send_cmd(ser, CMD_FORWARD)
                send_cmd(ser, CMD_FORWARD)
                send_cmd(ser, CMD_GRASP)
                time.sleep(20.0)
                for _ in range(3):
                    send_cmd(ser, "houtui")
                    time.sleep(0.2)
                found = True
                break
        if 'found' in locals() and found:
            break

    # 白色物块放下阶段，增加置信度过滤
    white_model = DetectMultiBackend('/root/bestwhite.pt', device='cpu')
    print("[*] 白色物块放下阶段")
    # 初次定位白块区域
    while True:
        send_cmd(ser, CMD_ROTATE_RIGHT)
        time.sleep(DETECT_INTERVAL)
        ret, frm = grab_latest_frame(cap)
        if not ret:
            continue
        if any(d['class'] == WHITE_CLASS for d in detect_yolo(frm, block_model)):
            break
    # 主循环：持续检测高置信度白块
    while True:
        ret, frm = grab_latest_frame(cap)
        if not ret:
            time.sleep(DETECT_INTERVAL)
            continue
        dets = detect_yolo(frm, white_model)
        whites = [d for d in dets if d['class'] == WHITE_CLASS and d['conf'] >= CONF_THRESHOLD_WHITE]
        if not whites:
            # 未检测到高置信度白块 → 原地右转继续搜索
            send_cmd(ser, CMD_ROTATE_RIGHT)
            time.sleep(DETECT_INTERVAL)
            continue
        wb = whites[0]
        # 白块足够大 → 前进 + 放下
        if wb['area'] >= WHITE_TRIGGER_AREA:
            for _ in range(FORWARD_AFTER_DETECT):
                send_cmd(ser, CMD_FORWARD)
                send_cmd(ser, CMD_FORWARD)
                send_cmd(ser, CMD_FORWARD)
                time.sleep(DETECT_INTERVAL)
            send_cmd(ser, CMD_FORWARD)
            send_cmd(ser, CMD_FORWARD)
            send_cmd(ser, CMD_FORWARD)
            send_cmd(ser, CMD_FORWARD)
            time.sleep(2.0)
            send_cmd(ser, CMD_FORWARD)
            send_cmd(ser, CMD_FORWARD)
            send_cmd(ser, CMD_RELEASE)
            break
        # 否则进行快速对准
        x1, x2 = wb['xyxy'][0], wb['xyxy'][2]
        off = ((x1 + x2) // 2) - center_x
        if abs(off) > CENTER_TOLERANCE:
            align(ser, off)
        else:
            send_cmd(ser, CMD_FORWARD)
            time.sleep(DETECT_INTERVAL)

    print("[*] 任务完成")
    cap.release()
    ser.close()

if __name__ == '__main__':
    main()
