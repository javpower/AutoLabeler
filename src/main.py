import sys
import os
import time
import json
import cv2
import datetime
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QRadioButton,
                             QButtonGroup, QFileDialog, QGroupBox, QStatusBar,
                             QLineEdit, QMessageBox, QCheckBox, QDoubleSpinBox)
from PyQt5.QtCore import QTimer, Qt, QRect, QPoint, QSize
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor

# ================= 默认配置 =================
DEFAULT_CLASS_TEXT = "hole, nut, bolt"
DEFAULT_OUTPUT_DIR = os.path.join(os.getcwd(), "dataset_output")  # 默认保存到当前目录


# ==========================================

class VideoWidget(QWidget):
    """
    核心渲染组件：手动控制绘制，彻底解决高分屏和缩放导致的坐标偏移问题
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.parent_ui = parent
        self.image = None
        self.img_rect = QRect()
        self.drawing = False
        self.start_pos = QPoint()
        self.current_pos = QPoint()
        self.mouse_pos = QPoint(-1, -1)

    def set_frame(self, frame):
        if frame is None: return
        h, w, ch = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), Qt.black)  # 背景黑

        if self.image is None:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "请打开视频文件")
            return

        # 1. 计算图片在窗口中的位置 (KeepAspectRatio)
        win_size = self.size()
        img_size = self.image.size()
        scaled_size = img_size.scaled(win_size, Qt.KeepAspectRatio)
        x = (win_size.width() - scaled_size.width()) // 2
        y = (win_size.height() - scaled_size.height()) // 2
        self.img_rect = QRect(x, y, scaled_size.width(), scaled_size.height())

        # 2. 画视频
        painter.drawImage(self.img_rect, self.image)

        # 3. 画已有的跟踪框
        if self.parent_ui.trackers:
            scale_x = self.img_rect.width() / self.image.width()
            scale_y = self.img_rect.height() / self.image.height()

            for t in self.parent_ui.trackers:
                real_x, real_y, real_w, real_h = t['bbox']
                cid = t['id']

                # 映射回 UI 坐标
                ui_x = int(real_x * scale_x) + self.img_rect.x()
                ui_y = int(real_y * scale_y) + self.img_rect.y()
                ui_w = int(real_w * scale_x)
                ui_h = int(real_h * scale_y)

                color = self.parent_ui.get_color(cid)
                painter.setPen(QPen(color, 2, Qt.SolidLine))
                painter.drawRect(ui_x, ui_y, ui_w, ui_h)

                # 画标签名
                name = self.parent_ui.get_class_name(cid)
                # 加个背景色让字看清楚点
                painter.fillRect(QRect(ui_x, ui_y - 18, len(name) * 10 + 10, 18), color)
                painter.setPen(Qt.black)
                painter.drawText(ui_x + 5, ui_y - 4, name)

        # 4. 画交互元素 (仅暂停时)
        if self.parent_ui.is_paused:
            # 十字准星
            if self.rect().contains(self.mouse_pos):
                painter.setPen(QPen(QColor(255, 255, 255, 150), 1, Qt.DashLine))
                painter.drawLine(self.mouse_pos.x(), 0, self.mouse_pos.x(), self.height())
                painter.drawLine(0, self.mouse_pos.y(), self.width(), self.mouse_pos.y())

            # 正在拖拽的红框
            if self.drawing:
                painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
                rect = QRect(self.start_pos, self.current_pos).normalized()
                painter.drawRect(rect)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.parent_ui.is_paused:
            if self.img_rect.contains(event.pos()):
                self.drawing = True
                self.start_pos = event.pos()
                self.current_pos = event.pos()

    def mouseMoveEvent(self, event):
        self.mouse_pos = event.pos()
        if self.drawing:
            # 限制不出图
            x = max(self.img_rect.left(), min(event.x(), self.img_rect.right()))
            y = max(self.img_rect.top(), min(event.y(), self.img_rect.bottom()))
            self.current_pos = QPoint(x, y)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing:
            self.drawing = False
            self.current_pos = event.pos()
            self.update()

            # 坐标逆向映射 (UI -> Video Real Pixels)
            rect = QRect(self.start_pos, self.current_pos).normalized()
            if self.img_rect.width() > 0 and self.img_rect.height() > 0:
                scale_x = self.image.width() / self.img_rect.width()
                scale_y = self.image.height() / self.img_rect.height()

                real_x = int((rect.x() - self.img_rect.x()) * scale_x)
                real_y = int((rect.y() - self.img_rect.y()) * scale_y)
                real_w = int(rect.width() * scale_x)
                real_h = int(rect.height() * scale_y)

                if real_w > 5 and real_h > 5:
                    self.parent_ui.add_tracker((real_x, real_y, real_w, real_h))


class LabelingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 自动标注工具 (Auto Labeling)")
        self.resize(1300, 850)

        # 核心逻辑变量
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.loop_video)
        self.is_paused = False
        self.trackers = []
        self.current_raw_frame = None
        self.class_names = []

        # 路径与配置
        self.output_dir = DEFAULT_OUTPUT_DIR

        # 自动采集 (pHash)
        self.hasher = cv2.img_hash.PHash_create()
        self.last_saved_hash = None
        self.auto_save_enabled = False

        self.init_ui()

    def init_ui(self):
        self.status = QStatusBar()
        self.setStatusBar(self.status)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # === 左侧: 视频区 ===
        self.video_widget = VideoWidget(self)
        v_box = QWidget()
        v_box.setStyleSheet("background-color: black;")
        vb_layout = QVBoxLayout(v_box)
        vb_layout.setContentsMargins(0, 0, 0, 0)
        vb_layout.addWidget(self.video_widget)
        layout.addWidget(v_box, stretch=4)

        # === 右侧: 控制面板 ===
        controls = QWidget()
        controls.setFixedWidth(320)
        c_layout = QVBoxLayout(controls)

        # 1. 项目设置
        grp_conf = QGroupBox("🛠 项目设置")
        l_conf = QVBoxLayout(grp_conf)

        # 标签设置
        l_conf.addWidget(QLabel("标签类别 (逗号分隔):"))
        self.txt_classes = QLineEdit(DEFAULT_CLASS_TEXT)
        l_conf.addWidget(self.txt_classes)
        btn_upd = QPushButton("🔄 更新标签")
        btn_upd.clicked.connect(self.update_classes)
        l_conf.addWidget(btn_upd)

        # 路径设置
        l_conf.addWidget(QLabel("存储路径:"))
        self.lbl_path = QLabel(self.output_dir)
        self.lbl_path.setStyleSheet("color: gray; font-size: 10px;")
        self.lbl_path.setWordWrap(True)
        l_conf.addWidget(self.lbl_path)

        btn_path = QPushButton("📂 选择保存文件夹")
        btn_path.clicked.connect(self.select_output_dir)
        l_conf.addWidget(btn_path)

        # 打开视频
        btn_open = QPushButton("🎥 打开视频文件")
        btn_open.setStyleSheet("background-color: #007ACC; color: white; font-weight: bold; margin-top: 5px;")
        btn_open.clicked.connect(self.open_video)
        l_conf.addWidget(btn_open)
        c_layout.addWidget(grp_conf)

        # 2. 类别选择
        self.grp_cls = QGroupBox("📦 当前标签")
        self.ly_cls = QVBoxLayout(self.grp_cls)
        self.btn_group = QButtonGroup()
        c_layout.addWidget(self.grp_cls)

        # 3. 自动采集
        grp_auto = QGroupBox("📸 自动采集")
        l_auto = QVBoxLayout(grp_auto)
        self.chk_auto = QCheckBox("启用智能去重采集")
        self.chk_auto.stateChanged.connect(self.toggle_auto)
        l_auto.addWidget(self.chk_auto)

        h_th = QHBoxLayout()
        h_th.addWidget(QLabel("相似度阈值(%):"))
        self.sp_th = QDoubleSpinBox()
        self.sp_th.setRange(0, 100)
        self.sp_th.setValue(95.0)
        h_th.addWidget(self.sp_th)
        l_auto.addLayout(h_th)
        c_layout.addWidget(grp_auto)

        # 4. 手动操作
        grp_act = QGroupBox("🎮 操作")
        l_act = QVBoxLayout(grp_act)

        self.btn_play = QPushButton("⏸ 暂停 (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_play.setEnabled(False)
        l_act.addWidget(self.btn_play)

        btn_save = QPushButton("💾 保存当前帧 (S)")
        btn_save.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; padding: 6px;")
        btn_save.clicked.connect(lambda: self.save_data(manual=True))
        l_act.addWidget(btn_save)

        h_bt = QHBoxLayout()
        btn_undo = QPushButton("↩️ 撤销 (D)")
        btn_undo.clicked.connect(self.undo)
        btn_clr = QPushButton("🗑 清空 (C)")
        btn_clr.clicked.connect(self.clear)
        h_bt.addWidget(btn_undo)
        h_bt.addWidget(btn_clr)
        l_act.addLayout(h_bt)
        c_layout.addWidget(grp_act)

        c_layout.addStretch()
        layout.addWidget(controls, stretch=1)

        self.update_classes()
        self.status.showMessage("就绪。请选择保存路径并打开视频。")

    # === 逻辑功能 ===

    def select_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择保存目录", self.output_dir)
        if d:
            self.output_dir = d
            self.lbl_path.setText(d)
            self.status.showMessage(f"保存路径已变更为: {d}")

    def update_classes(self):
        txt = self.txt_classes.text()
        if not txt.strip(): return
        self.class_names = [x.strip() for x in txt.split(',') if x.strip()]

        # 清除旧按钮
        while self.ly_cls.count():
            item = self.ly_cls.takeAt(0)
            if item.widget(): item.widget().deleteLater()

        self.btn_group = QButtonGroup()
        for i, name in enumerate(self.class_names):
            rb = QRadioButton(f"{name}")
            if i == 0: rb.setChecked(True)
            self.btn_group.addButton(rb, i)
            self.ly_cls.addWidget(rb)

    def get_color(self, cid):
        return QColor((cid * 70) % 255, (cid * 150) % 255, 220)

    def get_class_name(self, cid):
        return self.class_names[cid] if cid < len(self.class_names) else str(cid)

    def open_video(self):
        f, _ = QFileDialog.getOpenFileName(self, "打开视频", "")
        if f:
            if self.cap: self.cap.release()
            self.cap = cv2.VideoCapture(f)
            self.trackers = []
            self.last_saved_hash = None
            self.timer.start(30)
            self.is_paused = False
            self.btn_play.setEnabled(True)
            self.status.showMessage(f"正在播放: {os.path.basename(f)}")

    def toggle_play(self):
        if not self.cap: return
        if self.is_paused:
            self.timer.start(30)
            self.is_paused = False
            self.btn_play.setText("⏸ 暂停 (Space)")
        else:
            self.timer.stop()
            self.is_paused = True
            self.btn_play.setText("▶️ 播放 (Space)")
            self.video_widget.update()

    def toggle_auto(self, s):
        self.auto_save_enabled = (s == Qt.Checked)

    def loop_video(self):
        if not self.cap: return
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.trackers = []
            return

        # 跟踪更新
        valid = []
        for t in self.trackers:
            ok, box = t['tracker'].update(frame)
            if ok:
                t['bbox'] = box
                valid.append(t)
        self.trackers = valid
        self.current_raw_frame = frame.copy()

        # 自动采集逻辑
        if self.auto_save_enabled and self.trackers:
            self.check_auto_save()

        self.video_widget.set_frame(frame)

    def check_auto_save(self):
        if self.current_raw_frame is None: return
        curr_hash = self.hasher.compute(self.current_raw_frame)

        save = False
        if self.last_saved_hash is None:
            save = True
        else:
            diff = self.hasher.compare(curr_hash, self.last_saved_hash)
            sim = (1.0 - (diff / 64.0)) * 100.0
            if sim < self.sp_th.value():
                save = True

        if save:
            self.save_data(manual=False)
            self.last_saved_hash = curr_hash.copy()

    def add_tracker(self, bbox):
        if self.current_raw_frame is None: return
        tracker = cv2.TrackerCSRT_create()
        tracker.init(self.current_raw_frame, bbox)
        cid = self.btn_group.checkedId()
        if cid == -1: cid = 0
        self.trackers.append({'tracker': tracker, 'bbox': bbox, 'id': cid})
        self.video_widget.update()

    def clear(self):
        self.trackers = []
        self.video_widget.update()

    def undo(self):
        if self.trackers:
            self.trackers.pop()
            self.video_widget.update()

    def save_data(self, manual=True):
        if self.current_raw_frame is None or not self.trackers: return

        # 1. 构造直观的时间命名 (YYYYMMDD_HHMMSS_fff)
        now = datetime.datetime.now()
        fname = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]  # 保留毫秒前3位

        # 2. 准备目录
        p_img = os.path.join(self.output_dir, "images")
        p_lbl = os.path.join(self.output_dir, "labels")
        p_json = os.path.join(self.output_dir, "json_labels")
        for p in [p_img, p_lbl, p_json]:
            os.makedirs(p, exist_ok=True)

        # 3. 保存图片
        cv2.imwrite(os.path.join(p_img, f"{fname}.jpg"), self.current_raw_frame)

        h_img, w_img = self.current_raw_frame.shape[:2]
        yolo_lines = []
        json_objs = []

        for t in self.trackers:
            x, y, w, h = t['bbox']
            cid = t['id']
            c_name = self.get_class_name(cid)

            # YOLO Format
            cx, cy = (x + w / 2) / w_img, (y + h / 2) / h_img
            nw, nh = w / w_img, h / h_img
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            # JSON Format
            json_objs.append({
                "name": c_name,
                "x1": int(x), "y1": int(y),
                "x2": int(x + w), "y2": int(y + h)
            })

        # 4. 写入文件
        with open(os.path.join(p_lbl, f"{fname}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

        final_json = {"filename": f"{fname}.jpg", "labels": json_objs}
        with open(os.path.join(p_json, f"{fname}.json"), "w") as f:
            json.dump(final_json, f, indent=4)

        msg = f"已保存: {fname} ({len(self.trackers)} 目标)"
        self.status.showMessage(msg)
        if manual: print(f"Saved {fname}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key_S:
            self.save_data(manual=True)
        elif event.key() == Qt.Key_C:
            self.clear()
        elif event.key() == Qt.Key_D:
            self.undo()
        elif Qt.Key_1 <= event.key() <= Qt.Key_9:
            idx = event.key() - Qt.Key_1
            if idx < len(self.btn_group.buttons()):
                self.btn_group.button(idx).setChecked(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LabelingApp()
    win.show()
    sys.exit(app.exec_())