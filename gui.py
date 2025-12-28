#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import os
from PySide6 import QtCore, QtWidgets, QtGui
from ollama import OllamaClient
from main import CHARACTER_FILE
from database import Message

class LLMWorkerSignals(QtCore.QObject):
    """Qt signals for LLM worker thread communication."""
    result = QtCore.Signal(str)
    error = QtCore.Signal(str)
    finished = QtCore.Signal()

class LLMWorker(QtCore.QRunnable):
    """Worker thread for running LLM chat requests asynchronously."""
    
    def __init__(self, client, user_text, image_path=None):
        """Initialize LLM worker."""
        super().__init__()
        self.client = client
        self.user_text = user_text
        self.image_path = image_path
        self.signals = LLMWorkerSignals()

    def run(self):
        """Execute LLM chat request in background thread."""
        try:
            response = self.client.chat(self.user_text, self.image_path)
            self.signals.result.emit(response)
        except Exception as e:
            self.signals.error.emit(str(e))
        finally:
            self.signals.finished.emit()

class BaseMessageBubble(QtWidgets.QWidget):
    """Base widget for displaying a chat message bubble."""
    
    def __init__(self, text, role_color, text_color, h_padding, v_padding, alignment):
        super().__init__()
        self.alignment = alignment
        self.h_padding_total = h_padding * 2
        self.v_padding_total = v_padding * 2
        
        # Main layout for the bubble widget
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Frame container for the message
        self.frame = QtWidgets.QFrame()
        self.frame.setStyleSheet(
            f"""
            QFrame {{
                background-color: {role_color};
                border-radius: 8px;
                padding: {v_padding}px {h_padding}px;
            }}
            """
        )
        
        # Text label
        self.msg_label = QtWidgets.QLabel(text)
        self.msg_label.setWordWrap(True)
        self.msg_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.msg_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        
        self.msg_label.setStyleSheet(
            f"""
            QLabel {{
                color: {text_color};
                font-size: 13px;
                border: none;
                background: transparent;
                padding: 0px;
                margin: 0px;
            }}
            """
        )
        
        # Layout for the frame
        frame_layout = QtWidgets.QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.setSpacing(0)
        frame_layout.addWidget(self.msg_label)
        
        layout.addWidget(self.frame)
        
    def set_width_percentage(self, viewport_width, percentage=0.8):
        """Set the fixed width of the bubble based on viewport width."""
        if viewport_width > 0:
            target_width = int(viewport_width * percentage)
            self.setFixedWidth(target_width)
            
            # Calculate precise height for the text to avoid cutting off
            # We know the total width and the horizontal padding
            avail_width = target_width - self.h_padding_total
            if avail_width > 0:
                text = self.msg_label.text()
                font_metrics = QtGui.QFontMetrics(self.msg_label.font())
                rect = font_metrics.boundingRect(
                    QtCore.QRect(0, 0, avail_width, 0),
                    QtCore.Qt.TextFlag.TextWordWrap,
                    text
                )
                # Add a small buffer to be safe
                required_height = rect.height() + 4
                self.msg_label.setMinimumHeight(required_height)

            # Force layout updates
            self.frame.layout().activate()
            self.layout().activate()
            self.adjustSize()

class UserMessageBubble(BaseMessageBubble):
    """Widget for User messages (Right aligned)."""
    def __init__(self, text):
        # Greenish background for user
        super().__init__(
            text, 
            role_color="#e0f5e0", 
            text_color="#1c1c1c",
            h_padding=8,
            v_padding=6,
            alignment=QtCore.Qt.AlignmentFlag.AlignRight
        )

class AssistantMessageBubble(BaseMessageBubble):
    """Widget for Assistant messages (Left aligned)."""
    def __init__(self, text):
        # Blueish background for assistant
        super().__init__(
            text, 
            role_color="#e0ebff", 
            text_color="#1c1c1c",
            h_padding=12,
            v_padding=6,
            alignment=QtCore.Qt.AlignmentFlag.AlignLeft
        )

class WidthScrollArea(QtWidgets.QScrollArea):
    """Scroll area that resizes widget width to match viewport."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        # We don't enforce alignment here, we let the widget inside handle it
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        # We don't need to force fixed width on the widget here if setWidgetResizable(True) works.
        # But for the chat behavior (stretch at top), we usually want the container to expand.

class ChatWindow(QtWidgets.QMainWindow):
    """Main chat window GUI application."""
    
    def __init__(self):
        super().__init__()
        character_name = os.path.splitext(os.path.basename(CHARACTER_FILE))[0]
        self.setWindowTitle(f"AI Buddy - {character_name}")
        self.resize(400, 600)
        
        self.client = OllamaClient()
        self.thread_pool = QtCore.QThreadPool()
        self.selected_image_path = None

        self._setup_ui()
        
        # Delay loading history to ensure UI is ready
        QtCore.QTimer.singleShot(0, self._load_history)

    def _setup_ui(self):
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 2)
        main_layout.setSpacing(5)

        # Chat Area
        self.scroll_area = WidthScrollArea()
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        # Container widget for messages
        self.messages_widget = QtWidgets.QWidget()
        self.scroll_area.setWidget(self.messages_widget)
        self.scroll_area.setWidgetResizable(True)
        
        # Layout for messages
        self.messages_layout = QtWidgets.QVBoxLayout(self.messages_widget)
        self.messages_layout.setContentsMargins(5, 5, 5, 5)
        self.messages_layout.setSpacing(10)
        
        # Add a stretch at the TOP. This pushes everything else DOWN.
        # If content is small, it sits at the bottom.
        # Wait, "New messages always appear at the bottom, previous rise up".
        # "If few messages - free space at top".
        # This is exactly what addStretch(1) at the top does in a QVBoxLayout.
        self.messages_layout.addStretch(1)
        
        main_layout.addWidget(self.scroll_area, 1)

        # Input Area
        input_layout = QtWidgets.QHBoxLayout()
        
        # Image Button
        self.image_btn = QtWidgets.QPushButton("📷")
        self.image_btn.setFixedSize(36, 36)
        self.image_btn.clicked.connect(self._select_image)
        self.image_btn.setStyleSheet("""
            QPushButton {
                background-color: #dfdfdf;
                border: 1px solid #b0b0b0;
                border-radius: 4px;
                padding: 0px;
            }
            QPushButton:hover { background-color: #cecece; }
        """)
        input_layout.addWidget(self.image_btn)

        # Text Input
        self.input_field = QtWidgets.QLineEdit()
        self.input_field.setFixedHeight(36)
        self.input_field.setPlaceholderText("Write a message...")
        self.input_field.returnPressed.connect(self._send_message)
        self.input_field.setStyleSheet("""
            QLineEdit {
                border: 1px solid #b0b0b0;
                border-radius: 4px;
                padding: 0 8px;
                font-size: 13px;
            }
        """)
        input_layout.addWidget(self.input_field)

        # Send Button
        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.setFixedHeight(36)
        self.send_btn.clicked.connect(self._send_message)
        self.send_btn.setStyleSheet("""
            QPushButton {
                background-color: #dfdfdf;
                border: 1px solid #b0b0b0;
                border-radius: 4px;
                padding: 0 10px;
            }
            QPushButton:hover { background-color: #cecece; }
        """)
        input_layout.addWidget(self.send_btn)

        main_layout.addLayout(input_layout)

        # Image Preview Label
        self.image_label = QtWidgets.QLabel("")
        self.image_label.setStyleSheet("color: #666; font-size: 11px;")
        main_layout.addWidget(self.image_label)

    def _load_history(self):
        """Load and display last 20 messages from database."""
        history = Message.select().order_by(Message.timestamp.desc()).limit(20)
        # Reverse to chronological order (oldest first)
        # Because we have a stretch at the top, adding widgets appends them to the bottom.
        for msg in list(history)[::-1]:
            if msg.role == "user":
                self._add_message_bubble_widget(UserMessageBubble(msg.content))
            else:
                self._add_message_bubble_widget(AssistantMessageBubble(msg.content))
        
        # Initial resize and scroll
        self._update_bubble_widths()
        
        # Multiple attempts to scroll to bottom to handle layout updates
        QtCore.QTimer.singleShot(50, self._scroll_to_bottom)
        QtCore.QTimer.singleShot(150, self._scroll_to_bottom)
        QtCore.QTimer.singleShot(300, self._scroll_to_bottom)
        QtCore.QTimer.singleShot(500, self._scroll_to_bottom)

    def _select_image(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.gif)"
        )
        if file_path:
            self.selected_image_path = file_path
            self.image_label.setText(f"Image attached: {file_path.split('/')[-1]}")

    def _add_message_bubble_widget(self, bubble):
        """Add a bubble widget to the layout."""
        # Add to layout (it will be added after the stretch and previous messages)
        self.messages_layout.addWidget(bubble, alignment=bubble.alignment)
        
        # Update widths immediately
        viewport_width = self.scroll_area.viewport().width()
        bubble.set_width_percentage(viewport_width)

    def _add_message(self, role, text):
        """Helper to create and add a bubble based on role."""
        if role == "user":
            bubble = UserMessageBubble(text)
        else:
            bubble = AssistantMessageBubble(text)
        
        self._add_message_bubble_widget(bubble)
        
        # Force scroll to bottom
        self._scroll_to_bottom()
        QtCore.QTimer.singleShot(50, self._scroll_to_bottom)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_bubble_widths()

    def _update_bubble_widths(self):
        """Update fixed width of all message bubbles to 80% of viewport."""
        viewport_width = self.scroll_area.viewport().width()
        if viewport_width <= 0:
            return

        # Iterate over layout items
        # Note: Index 0 is the stretch item if we added it first.
        for i in range(self.messages_layout.count()):
            item = self.messages_layout.itemAt(i)
            if item.widget() and isinstance(item.widget(), BaseMessageBubble):
                bubble = item.widget()
                bubble.set_width_percentage(viewport_width)
                # Re-apply alignment just in case
                self.messages_layout.setAlignment(bubble, bubble.alignment)

    def _scroll_to_bottom(self):
        """Scroll to the bottom."""
        # Force layout update
        self.messages_widget.updateGeometry()
        self.scroll_area.updateGeometry()
        
        scrollbar = self.scroll_area.verticalScrollBar()
        # Check if we need to scroll again slightly later (double check)
        max_val = scrollbar.maximum()
        scrollbar.setValue(max_val)
        
        if scrollbar.value() < max_val:
             QtCore.QTimer.singleShot(10, self._scroll_to_bottom)
        
    def _send_message(self):
        text = self.input_field.text().strip()
        if not text and not self.selected_image_path:
            return

        self.input_field.clear()
        self.input_field.setEnabled(False)
        self.send_btn.setEnabled(False)
        
        display_text = text
        if self.selected_image_path:
            display_text += f"\n[Image: {self.selected_image_path.split('/')[-1]}]"
        
        self._add_message("user", display_text)
        
        worker = LLMWorker(self.client, text, self.selected_image_path)
        worker.signals.result.connect(self._on_llm_result)
        worker.signals.error.connect(self._on_llm_error)
        worker.signals.finished.connect(self._on_llm_finished)
        
        self.thread_pool.start(worker)
        
        self.selected_image_path = None
        self.image_label.setText("")

    def _on_llm_result(self, response):
        self._add_message("Assistant", response)

    def _on_llm_error(self, error_msg):
        self._add_message("Assistant", f"Error: {error_msg}") # Treat error as assistant message for consistency

    def _on_llm_finished(self):
        self.input_field.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input_field.setFocus()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())
