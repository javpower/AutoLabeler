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
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QScreen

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
        self.setFocusPolicy(Qt.StrongFocus)  # 允许接收键盘事件
        self.parent_ui = parent
        self.image = None
        self.img_rect = QRect()
        self.drawing = False
        self.start_pos = QPoint()
        self.current_pos = QPoint()
        self.mouse_pos = QPoint(-1, -1)

        # 缩放和平移
        self.zoom_level = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 10.0
        self.pan_offset = QPoint(0, 0)
        self.is_panning = False
        self.pan_start_pos = QPoint()
        self.pan_start_offset = QPoint()

        # 标注框编辑
        self.selected_box_index = -1
        self.hover_box_index = -1
        self.edit_mode = None  # 'move', 'resize_tl', 'resize_tr', 'resize_bl', 'resize_br'
        self.edit_start_pos = QPoint()
        self.edit_start_bbox = None
        self.resize_handle_size = 8

    def set_frame(self, frame):
        if frame is None: return
        h, w, ch = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.update()

    # ==================== 坐标转换方法 ====================

    def _get_display_rect(self):
        """计算实际显示区域"""
        if self.image is None:
            return None

        # 计算基础显示区域
        win_size = self.size()
        img_size = self.image.size()
        scaled_size = img_size.scaled(win_size, Qt.KeepAspectRatio)
        x = (win_size.width() - scaled_size.width()) // 2
        y = (win_size.height() - scaled_size.height()) // 2
        base_rect = QRect(x, y, scaled_size.width(), scaled_size.height())

        # 应用 zoom
        scaled_w = int(base_rect.width() * self.zoom_level)
        scaled_h = int(base_rect.height() * self.zoom_level)

        # 居中 + 平移
        display_x = base_rect.x() + (base_rect.width() - scaled_w) // 2 + self.pan_offset.x()
        display_y = base_rect.y() + (base_rect.height() - scaled_h) // 2 + self.pan_offset.y()

        return QRect(display_x, display_y, scaled_w, scaled_h)

    def ui_to_video_coord(self, ui_pos):
        """UI坐标转换为视频原始坐标"""
        display_rect = self._get_display_rect()
        if display_rect is None or not display_rect.contains(ui_pos):
            return None

        # 相对于 display_rect 的坐标
        rel_x = ui_pos.x() - display_rect.x()
        rel_y = ui_pos.y() - display_rect.y()

        # 转换到视频坐标
        video_x = rel_x * self.image.width() / display_rect.width()
        video_y = rel_y * self.image.height() / display_rect.height()

        return (int(video_x), int(video_y))

    def video_to_ui_coord(self, video_pos):
        """视频原始坐标转换为UI坐标"""
        display_rect = self._get_display_rect()
        if display_rect is None:
            return QPoint()

        video_x, video_y = video_pos

        # 映射到显示区域
        ui_x = display_rect.x() + video_x * display_rect.width() / self.image.width()
        ui_y = display_rect.y() + video_y * display_rect.height() / self.image.height()

        return QPoint(int(ui_x), int(ui_y))

    def ui_rect_to_video_rect(self, ui_rect):
        """UI矩形转换为视频原始坐标"""
        display_rect = self._get_display_rect()
        if display_rect is None:
            return None

        # 转换左上角和右下角
        tl = self.ui_to_video_coord(ui_rect.topLeft())
        br = self.ui_to_video_coord(ui_rect.bottomRight())

        if tl is None or br is None:
            return None

        real_x = min(tl[0], br[0])
        real_y = min(tl[1], br[1])
        real_w = abs(br[0] - tl[0])
        real_h = abs(br[1] - tl[1])

        # 边界限制
        img_w, img_h = self.image.width(), self.image.height()
        real_x = max(0, min(real_x, img_w - 1))
        real_y = max(0, min(real_y, img_h - 1))
        real_w = max(5, min(real_w, img_w - real_x))
        real_h = max(5, min(real_h, img_h - real_y))

        return (int(real_x), int(real_y), int(real_w), int(real_h))

    def get_box_ui_rect(self, bbox):
        """获取标注框在UI坐标中的矩形"""
        display_rect = self._get_display_rect()
        if display_rect is None:
            return None

        real_x, real_y, real_w, real_h = bbox

        # 映射到显示坐标
        ui_x = display_rect.x() + real_x * display_rect.width() / self.image.width()
        ui_y = display_rect.y() + real_y * display_rect.height() / self.image.height()
        ui_w = real_w * display_rect.width() / self.image.width()
        ui_h = real_h * display_rect.height() / self.image.height()

        return QRect(int(ui_x), int(ui_y), int(ui_w), int(ui_h))

    def hit_test_box(self, ui_pos, box_index):
        """检测鼠标点击位置与标注框的关系"""
        if box_index < 0 or box_index >= len(self.parent_ui.trackers):
            return None

        tracker = self.parent_ui.trackers[box_index]
        bbox = tracker['bbox']

        ui_rect = self.get_box_ui_rect(bbox)
        if ui_rect is None:
            return None

        # 检测调整手柄
        handles = self.get_resize_handles(ui_rect)
        for handle_name, handle_rect in handles.items():
            if handle_rect.contains(ui_pos):
                return handle_name

        # 检测框内
        if ui_rect.contains(ui_pos):
            return 'move'

        return None

    def get_resize_handles(self, ui_rect):
        """获取标注框的调整手柄区域"""
        hs = self.resize_handle_size
        half_hs = hs // 2

        return {
            'resize_tl': QRect(ui_rect.left() - half_hs, ui_rect.top() - half_hs, hs, hs),
            'resize_tr': QRect(ui_rect.right() - half_hs, ui_rect.top() - half_hs, hs, hs),
            'resize_bl': QRect(ui_rect.left() - half_hs, ui_rect.bottom() - half_hs, hs, hs),
            'resize_br': QRect(ui_rect.right() - half_hs, ui_rect.bottom() - half_hs, hs, hs),
        }

    def update_hover_state(self, ui_pos):
        """更新鼠标悬停状态"""
        self.hover_box_index = -1

        if not self.parent_ui.is_paused or not self.parent_ui.trackers:
            return

        for i in range(len(self.parent_ui.trackers) - 1, -1, -1):
            if self.hit_test_box(ui_pos, i):
                self.hover_box_index = i
                break

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), Qt.black)

        if self.image is None:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "请打开视频文件")
            return

        # 1. 计算基础 img_rect（居中显示）
        win_size = self.size()
        img_size = self.image.size()
        scaled_size = img_size.scaled(win_size, Qt.KeepAspectRatio)
        x = (win_size.width() - scaled_size.width()) // 2
        y = (win_size.height() - scaled_size.height()) // 2
        base_img_rect = QRect(x, y, scaled_size.width(), scaled_size.height())
        self.img_rect = base_img_rect

        # 2. 计算实际显示区域（应用 zoom 后）
        scaled_w = int(base_img_rect.width() * self.zoom_level)
        scaled_h = int(base_img_rect.height() * self.zoom_level)
        display_x = base_img_rect.x() + (base_img_rect.width() - scaled_w) // 2 + self.pan_offset.x()
        display_y = base_img_rect.y() + (base_img_rect.height() - scaled_h) // 2 + self.pan_offset.y()
        display_rect = QRect(display_x, display_y, scaled_w, scaled_h)

        # 3. 画视频（缩放后）
        painter.drawImage(display_rect, self.image)

        # 4. 计算缩放比例
        scale_x = display_rect.width() / self.image.width()
        scale_y = display_rect.height() / self.image.height()

        # 5. 画标注框
        if self.parent_ui.trackers:
            for idx, t in enumerate(self.parent_ui.trackers):
                real_x, real_y, real_w, real_h = t['bbox']
                cid = t['id']

                # 直接映射到显示坐标
                ui_x = int(real_x * scale_x) + display_rect.x()
                ui_y = int(real_y * scale_y) + display_rect.y()
                ui_w = int(real_w * scale_x)
                ui_h = int(real_h * scale_y)

                ui_rect = QRect(ui_x, ui_y, ui_w, ui_h)

                # 选择颜色
                if idx == self.selected_box_index:
                    color = QColor(255, 255, 0)
                    pen_width = 3
                elif idx == self.hover_box_index:
                    color = QColor(255, 255, 255, 180)
                    pen_width = 2
                else:
                    color = self.parent_ui.get_color(cid)
                    pen_width = 2

                painter.setPen(QPen(color, pen_width, Qt.SolidLine))
                painter.drawRect(ui_rect)

                # 画标签名
                name = self.parent_ui.get_class_name(cid)
                painter.fillRect(QRect(ui_x, ui_y - 18, len(name) * 10 + 10, 18), color)
                painter.setPen(Qt.black)
                painter.drawText(ui_x + 5, ui_y - 4, name)

                # 如果被选中，画调整手柄
                if idx == self.selected_box_index:
                    self.draw_resize_handles(painter, ui_rect)

        # 6. 画交互元素
        if self.parent_ui.is_paused:
            # 十字准星
            if self.rect().contains(self.mouse_pos):
                painter.setPen(QPen(QColor(255, 255, 255, 150), 1, Qt.DashLine))
                painter.drawLine(self.mouse_pos.x(), 0, self.mouse_pos.x(), self.height())
                painter.drawLine(0, self.mouse_pos.y(), self.width(), self.mouse_pos.y())

            # 正在绘制的新框
            if self.drawing:
                painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
                rect = QRect(self.start_pos, self.current_pos).normalized()
                painter.drawRect(rect)

    def draw_resize_handles(self, painter, ui_rect):
        """绘制调整手柄"""
        hs = self.resize_handle_size
        half_hs = hs // 2

        corners = [
            ui_rect.topLeft(),
            ui_rect.topRight(),
            ui_rect.bottomLeft(),
            ui_rect.bottomRight()
        ]

        painter.setBrush(QColor(255, 255, 0))
        painter.setPen(QPen(Qt.black, 1))

        for pos in corners:
            handle_rect = QRect(pos.x() - half_hs, pos.y() - half_hs, hs, hs)
            painter.drawRect(handle_rect)

    def mousePressEvent(self, event):
        if not self.parent_ui.is_paused:
            return

        if event.button() == Qt.LeftButton:
            # Shift + 左键 = 平移（使用 modifiers 检查，更可靠）
            if event.modifiers() & Qt.ShiftModifier:
                self.is_panning = True
                self.pan_start_pos = event.pos()
                self.pan_start_offset = QPoint(self.pan_offset)
                self.setCursor(Qt.ClosedHandCursor)
                print(f"[平移] 开始平移")
                return

            # 优先检测是否点击了已有标注框
            clicked_box = None
            for i in range(len(self.parent_ui.trackers) - 1, -1, -1):
                hit_result = self.hit_test_box(event.pos(), i)
                if hit_result:
                    clicked_box = (i, hit_result)
                    break

            if clicked_box:
                # 开始编辑已有框
                box_idx, edit_mode = clicked_box
                self.selected_box_index = box_idx
                self.edit_mode = edit_mode
                self.edit_start_pos = event.pos()

                # 记录原始坐标
                tracker = self.parent_ui.trackers[box_idx]
                self.edit_start_bbox = list(tracker['bbox'])

                # 保存到撤销栈
                self.parent_ui.save_undo_state()

                print(f"[编辑] 选中标注框 #{box_idx}, 模式: {edit_mode}")

            elif self._get_display_rect().contains(event.pos()):
                # 开始绘制新框
                self.drawing = True
                self.start_pos = event.pos()
                self.current_pos = event.pos()
                self.selected_box_index = -1

            self.update()

    def mouseMoveEvent(self, event):
        self.mouse_pos = event.pos()

        if self.is_panning:
            # 平移模式
            delta = event.pos() - self.pan_start_pos
            self.pan_offset = self.pan_start_offset + delta
            self.update()
            return

        if self.edit_mode and self.selected_box_index >= 0:
            # 编辑标注框模式
            self.handle_box_edit(event.pos())
            self.update()
            return

        if self.drawing:
            # 绘制新框模式
            self.current_pos = event.pos()
            self.update()

        # 更新悬停状态（用于光标样式反馈）
        self.update_hover_state(event.pos())

        # 更新光标样式
        if self.hover_box_index >= 0:
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.is_panning:
                self.is_panning = False
                self.setCursor(Qt.CrossCursor)
                print(f"[平移] 平移结束，偏移: ({self.pan_offset.x()}, {self.pan_offset.y()})")
            elif self.edit_mode:
                self.edit_mode = None
                print(f"[编辑] 编辑完成")
            elif self.drawing:
                # 完成新框绘制
                self.drawing = False
                self.current_pos = event.pos()
                self.update()

                # 坐标逆向映射
                rect = QRect(self.start_pos, self.current_pos).normalized()
                video_rect = self.ui_rect_to_video_rect(rect)
                if video_rect and video_rect[2] > 5 and video_rect[3] > 5:
                    self.parent_ui.add_tracker(video_rect)

    def wheelEvent(self, event):
        """滚轮缩放：以鼠标位置为中心"""
        if not self.parent_ui.is_paused:
            return

        mouse_ui_pos = event.pos()
        mouse_video_pos = self.ui_to_video_coord(mouse_ui_pos)

        if mouse_video_pos is None:
            return

        # 计算新的缩放级别（增加灵敏度）
        angle = event.angleDelta().y()
        zoom_factor = 1.2 if angle > 0 else 0.8

        old_zoom = self.zoom_level
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom_level * zoom_factor))

        if new_zoom == old_zoom:
            return

        # 计算缩放前后鼠标视频点在UI中的位置
        # 缩放前
        old_display_rect = self._get_display_rect()
        old_ui_x = old_display_rect.x() + mouse_video_pos[0] * old_display_rect.width() / self.image.width()
        old_ui_y = old_display_rect.y() + mouse_video_pos[1] * old_display_rect.height() / self.image.height()

        # 缩放后（pan_offset 不变）
        win_size = self.size()
        img_size = self.image.size()
        scaled_size = img_size.scaled(win_size, Qt.KeepAspectRatio)
        base_rect = QRect((win_size.width() - scaled_size.width()) // 2,
                          (win_size.height() - scaled_size.height()) // 2,
                          scaled_size.width(), scaled_size.height())

        new_w = int(base_rect.width() * new_zoom)
        new_h = int(base_rect.height() * new_zoom)
        new_ui_x = base_rect.x() + (base_rect.width() - new_w) // 2 + self.pan_offset.x()
        new_ui_x += mouse_video_pos[0] * new_w / self.image.width()
        new_ui_y = base_rect.y() + (base_rect.height() - new_h) // 2 + self.pan_offset.y()
        new_ui_y += mouse_video_pos[1] * new_h / self.image.height()

        # 调整 pan_offset 使鼠标下的点保持不变
        self.pan_offset += QPoint(int(old_ui_x - new_ui_x), int(old_ui_y - new_ui_y))

        self.zoom_level = new_zoom
        self.parent_ui.update_zoom_display()
        self.update()

    def handle_box_edit(self, current_pos):
        """处理标注框编辑"""
        if self.edit_start_bbox is None:
            return

        display_rect = self._get_display_rect()
        if display_rect is None:
            return

        # 计算鼠标移动增量（转换为视频原始坐标）
        delta_ui = current_pos - self.edit_start_pos

        delta_video_x = delta_ui.x() * self.image.width() / display_rect.width()
        delta_video_y = delta_ui.y() * self.image.height() / display_rect.height()

        sx, sy, sw, sh = self.edit_start_bbox
        img_w, img_h = self.image.width(), self.image.height()

        # 根据编辑模式调整坐标
        if self.edit_mode == 'move':
            new_x = int(sx + delta_video_x)
            new_y = int(sy + delta_video_y)
            new_w, new_h = int(sw), int(sh)
            # 边界限制
            new_x = max(0, min(new_x, img_w - new_w))
            new_y = max(0, min(new_y, img_h - new_h))

        elif self.edit_mode == 'resize_br':
            new_x, new_y = int(sx), int(sy)
            new_w = max(10, min(int(sw + delta_video_x), img_w - sx))
            new_h = max(10, min(int(sh + delta_video_y), img_h - sy))

        elif self.edit_mode == 'resize_tl':
            new_x = max(0, min(int(sx + delta_video_x), int(sx + sw) - 10))
            new_y = max(0, min(int(sy + delta_video_y), int(sy + sh) - 10))
            new_w = max(10, int(sw) - (new_x - sx))
            new_h = max(10, int(sh) - (new_y - sy))

        elif self.edit_mode == 'resize_tr':
            new_x = int(sx)
            new_y = max(0, min(int(sy + delta_video_y), int(sy + sh) - 10))
            new_w = max(10, min(int(sw + delta_video_x), img_w - sx))
            new_h = max(10, int(sh) - (new_y - sy))

        elif self.edit_mode == 'resize_bl':
            new_x = max(0, min(int(sx + delta_video_x), int(sx + sw) - 10))
            new_y = int(sy)
            new_w = max(10, int(sw) - (new_x - sx))
            new_h = max(10, min(int(sh + delta_video_y), img_h - sy))

        else:
            return

        tracker = self.parent_ui.trackers[self.selected_box_index]
        tracker['bbox'] = (new_x, new_y, new_w, new_h)


class LabelingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 自动标注工具 (Auto Labeling)")

        # 自适应屏幕尺寸
        screen = QApplication.primaryScreen()
        screen_size = screen.availableGeometry()
        window_width = int(screen_size.width() * 0.9)
        window_height = int(screen_size.height() * 0.85)
        self.resize(window_width, window_height)

        # 窗口居中
        x = (screen_size.width() - window_width) // 2
        y = (screen_size.height() - window_height) // 2
        self.move(x, y)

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

        # 追踪丢失处理模式: 'continue' = 继续, 'pause' = 暂停等待补框
        self.tracker_lost_mode = 'continue'

        # 撤销历史
        self.undo_stack = []
        self.max_undo_depth = 50

        # 视频信息
        self.video_info = {}

        # 改进的配色方案
        self.color_palette = [
            QColor(231, 76, 60),    # 红色
            QColor(52, 152, 219),   # 蓝色
            QColor(46, 204, 113),   # 绿色
            QColor(155, 89, 182),   # 紫色
            QColor(241, 196, 15),   # 黄色
            QColor(230, 126, 34),   # 橙色
            QColor(26, 188, 156),   # 青色
            QColor(52, 73, 94),     # 深蓝灰
        ]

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

        # 3.5 追踪丢失处理
        grp_track = QGroupBox("追踪丢失处理")
        l_track = QVBoxLayout(grp_track)

        self.rb_continue = QRadioButton("继续播放（移除丢失目标）")
        self.rb_continue.setChecked(True)
        self.rb_continue.toggled.connect(lambda: self.set_tracker_mode('continue'))
        l_track.addWidget(self.rb_continue)

        self.rb_pause = QRadioButton("暂停等待（保留目标位置）")
        self.rb_pause.toggled.connect(lambda: self.set_tracker_mode('pause'))
        l_track.addWidget(self.rb_pause)

        c_layout.addWidget(grp_track)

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

        # 5. 缩放控制
        grp_zoom = QGroupBox("🔍 缩放控制")
        l_zoom = QVBoxLayout(grp_zoom)

        self.lbl_zoom = QLabel("缩放: 100%")
        self.lbl_zoom.setAlignment(Qt.AlignCenter)
        l_zoom.addWidget(self.lbl_zoom)

        btn_reset_zoom = QPushButton("↺ 复位缩放")
        btn_reset_zoom.clicked.connect(self.reset_zoom)
        l_zoom.addWidget(btn_reset_zoom)

        c_layout.addWidget(grp_zoom)

        # 6. 视频信息
        grp_info = QGroupBox("📊 视频信息")
        l_info = QVBoxLayout(grp_info)

        self.lbl_video_info = QLabel("未加载视频")
        self.lbl_video_info.setWordWrap(True)
        self.lbl_video_info.setStyleSheet("font-size: 11px; color: #555;")
        l_info.addWidget(self.lbl_video_info)

        c_layout.addWidget(grp_info)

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
        """改进的颜色分配算法"""
        # 使用预定义调色板
        if cid < len(self.color_palette):
            return self.color_palette[cid]
        # 超出范围时使用 HSL 生成
        import colorsys
        hue = (cid * 0.618033988749895) % 1  # 黄金角度
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        return QColor(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))

    def get_class_name(self, cid):
        return self.class_names[cid] if cid < len(self.class_names) else str(cid)

    # ==================== 新增方法 ====================

    def save_undo_state(self):
        """保存当前状态到撤销栈"""
        state = []
        for t in self.trackers:
            state.append({
                'bbox': tuple(t['bbox']),
                'id': t['id']
            })
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_undo_depth:
            self.undo_stack.pop(0)

    def undo_multi(self):
        """多步撤销"""
        if not self.undo_stack:
            self.status.showMessage("没有可撤销的操作")
            return

        prev_state = self.undo_stack.pop()

        # 重建 trackers
        self.trackers = []
        for t_data in prev_state:
            if self.current_raw_frame is not None:
                tracker = cv2.TrackerCSRT_create()
                tracker.init(self.current_raw_frame, t_data['bbox'])
                self.trackers.append({
                    'tracker': tracker,
                    'bbox': t_data['bbox'],
                    'id': t_data['id']
                })

        # 清除选中状态
        self.video_widget.selected_box_index = -1
        self.video_widget.update()
        self.status.showMessage(f"已撤销，剩余 {len(self.undo_stack)} 步")

    def jump_frames(self, delta):
        """跳转指定帧数"""
        if not self.cap:
            return

        current = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        total = self.video_info.get('frame_count', 0)

        new_frame = int(current + delta)
        new_frame = max(0, min(total - 1, new_frame))

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)

        ret, frame = self.cap.read()
        if ret:
            self.current_raw_frame = frame.copy()
            self.video_widget.set_frame(frame)
            self.update_video_info_display()
            direction = "前进" if delta > 0 else "后退"
            print(f"[跳转] {direction} {abs(delta)} 帧 -> 帧 {int(new_frame)}")

    def reset_zoom(self):
        """缩放复位"""
        self.video_widget.zoom_level = 1.0
        self.video_widget.pan_offset = QPoint(0, 0)
        self.update_zoom_display()
        self.video_widget.update()

    def delete_selected_box(self):
        """删除选中的标注框"""
        idx = self.video_widget.selected_box_index
        if 0 <= idx < len(self.trackers):
            # 保存撤销状态
            self.save_undo_state()
            class_name = self.get_class_name(self.trackers[idx]['id'])
            self.trackers.pop(idx)
            self.video_widget.selected_box_index = -1
            self.video_widget.update()
            self.status.showMessage("已删除选中的标注框")
            print(f"[删除] {class_name}")

    def update_zoom_display(self):
        """更新缩放比例显示"""
        if hasattr(self, 'lbl_zoom'):
            self.lbl_zoom.setText(f"缩放: {int(self.video_widget.zoom_level * 100)}%")

    def update_video_info_display(self):
        """更新视频信息显示"""
        if not self.cap or not hasattr(self, 'lbl_video_info'):
            return

        current = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        info = self.video_info

        text = f"分辨率: {info.get('width', 0)}x{info.get('height', 0)}\n"
        text += f"帧率: {info.get('fps', 0):.1f} fps\n"
        text += f"帧号: {current} / {info.get('frame_count', 0)}"

        self.lbl_video_info.setText(text)

    def open_video(self):
        f, _ = QFileDialog.getOpenFileName(self, "打开视频", "")
        if f:
            if self.cap: self.cap.release()
            self.cap = cv2.VideoCapture(f)
            self.trackers = []
            self.last_saved_hash = None
            self.undo_stack = []

            # 提取视频信息
            self.video_info = {
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            }
            self.update_video_info_display()

            # 重置缩放状态
            self.video_widget.zoom_level = 1.0
            self.video_widget.pan_offset = QPoint(0, 0)
            self.video_widget.selected_box_index = -1
            self.update_zoom_display()

            self.timer.start(30)
            self.is_paused = False
            self.btn_play.setEnabled(True)
            self.btn_play.setText("暂停 (Space)")

            info = self.video_info
            print(f"[打开] {os.path.basename(f)}")
            print(f"[视频] 分辨率: {info['width']}x{info['height']}, "
                  f"帧率: {info['fps']:.1f}fps, 总帧数: {info['frame_count']}")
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

    def set_tracker_mode(self, mode):
        """设置追踪丢失处理模式"""
        self.tracker_lost_mode = mode
        mode_name = "继续" if mode == 'continue' else "暂停"
        self.status.showMessage(f"追踪丢失模式: {mode_name}")

    def loop_video(self):
        if not self.cap: return
        ret, frame = self.cap.read()
        if not ret:
            # 视频结束，停止播放
            self.timer.stop()
            self.is_paused = True
            self.btn_play.setText("播放完成")
            self.status.showMessage("视频播放完成")
            self.video_widget.update()
            return

        # 跟踪更新
        valid = []
        lost_count = 0
        for t in self.trackers:
            ok, box = t['tracker'].update(frame)
            if ok:
                t['bbox'] = box
                valid.append(t)
            else:
                lost_count += 1
                if self.tracker_lost_mode == 'continue':
                    # 丢失后继续，移除该追踪器
                    pass
                else:
                    # 丢失后暂停，保留追踪器
                    valid.append(t)

        if self.tracker_lost_mode == 'continue':
            self.trackers = valid
            if lost_count > 0:
                print(f"[追踪] 丢失 {lost_count} 个目标，已移除")
        else:
            self.trackers = valid
            # 如果有丢失，暂停并提示
            if lost_count > 0:
                self.timer.stop()
                self.is_paused = True
                self.btn_play.setText("继续 (Space)")
                self.status.showMessage(f"追踪丢失 {lost_count} 个目标，已暂停，请补框后继续")
                print(f"[追踪] 丢失 {lost_count} 个目标，已暂停，请补框后继续")
                self.video_widget.update()
                return

        self.current_raw_frame = frame.copy()

        # 自动采集逻辑
        if self.auto_save_enabled and self.trackers:
            self.check_auto_save()

        self.video_widget.set_frame(frame)
        self.update_video_info_display()

    def check_auto_save(self):
        if self.current_raw_frame is None: return
        curr_hash = self.hasher.compute(self.current_raw_frame)

        save = False
        if self.last_saved_hash is None:
            save = True
            print(f"[自动采集] 首次保存")
        else:
            diff = self.hasher.compare(curr_hash, self.last_saved_hash)
            sim = (1.0 - (diff / 64.0)) * 100.0
            if sim < self.sp_th.value():
                save = True
                print(f"[自动采集] 相似度 {sim:.1f}% < {self.sp_th.value()}%, 已保存")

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
        class_name = self.get_class_name(cid)
        print(f"[添加] {class_name} at ({bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]})")
        self.video_widget.update()

    def clear(self):
        count = len(self.trackers)
        self.trackers = []
        self.video_widget.selected_box_index = -1
        self.video_widget.update()
        if count > 0:
            print(f"[清空] 移除 {count} 个标注框")

    def undo(self):
        if self.trackers:
            self.trackers.pop()
            # 如果选中的索引超出范围，重置它
            if self.video_widget.selected_box_index >= len(self.trackers):
                self.video_widget.selected_box_index = -1
            self.video_widget.update()
            print(f"[撤销] 剩余 {len(self.trackers)} 个标注框")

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
        if manual:
            print(f"[保存] {fname} ({len(self.trackers)} 个目标)")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key_S:
            self.save_data(manual=True)
        elif event.key() == Qt.Key_C:
            self.clear()
        elif event.key() == Qt.Key_D:
            self.undo()
        elif event.key() == Qt.Key_Left:
            self.jump_frames(-5)
        elif event.key() == Qt.Key_Right:
            self.jump_frames(5)
        elif event.key() == Qt.Key_Delete:
            self.delete_selected_box()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_Z:
            self.undo_multi()
        elif Qt.Key_1 <= event.key() <= Qt.Key_9:
            idx = event.key() - Qt.Key_1
            if idx < len(self.btn_group.buttons()):
                self.btn_group.button(idx).setChecked(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LabelingApp()
    win.show()
    sys.exit(app.exec_())