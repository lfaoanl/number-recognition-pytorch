import cv2
import numpy as np
from image_resize import convert_image, count_files
import torch

data_folder = "datasets/test"

class MainWindow:
    def __init__(self, trainer=None):
        self.trainer = trainer
        self.training_mode = True
        self.drawing = False
        self.ix, self.iy = -1, -1

        self.img = np.zeros((768, 512), dtype=np.uint8)
        self.prev_img = self.img.copy()

        self.base_color = 200
        self.canvas = np.full((768, 1080), self.base_color, dtype=np.uint8)

        self.probs = None

    def draw(self):
        cv2.namedWindow("Draw", cv2.WINDOW_GUI_NORMAL)

        size = self.canvas.shape
        cv2.resizeWindow("Draw", size[1], size[0])

        cv2.setMouseCallback("Draw", self.handleDrawing)

        while True:
            self.drawCanvas()
            self.drawUI()

            input_result = self.handleInput()
            if input_result == "exit":
                break
        cv2.destroyAllWindows()

    def drawCanvas(self):
        self.canvas[0:self.img.shape[0], 0:self.img.shape[1]] = self.img
        cv2.imshow("Draw", self.canvas)

    def drawUI(self):
        start_x = self.img.shape[1] + 20
        start_y = 40

        # Clear the area to the right of the drawing canvas
        self.canvas[start_y:self.canvas.shape[0] - 48, start_x:self.canvas.shape[1] - 32] = self.base_color

        mode_text = "Training Mode" if self.training_mode else "Guessing mode"
        cv2.putText(self.canvas, mode_text, (start_x, start_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,), 2)
        instructions = [
            "Press 't' to train for one epoch",
            "Press 'c' to clear the canvas",
            "Press 'z' to undo the last stroke",
            "Press ESC to exit"
        ]

        # if self.training_mode:
        instructions.append("Press 0-9 to save the drawing")
        
        for i, instruction in enumerate(instructions):
            cv2.putText(self.canvas, instruction, (start_x, start_y + 40 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)


        cv2.putText(self.canvas, "Training data", (start_x, start_y + 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,), 2)

        acc_text = "Accuracy:       "
        acc_text += f"{self.trainer.outputs['accuracy']:.2f}" if self.trainer.outputs["accuracy"] is not None else "N/A"
        cv2.putText(self.canvas, acc_text, (start_x, start_y + 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)

        loss_text ="Loss:           "
        loss_text += f"{self.trainer.outputs['loss']:.5f}" if self.trainer.outputs["loss"] is not None else "N/A"
        loss_text += " (lower is better)"
        cv2.putText(self.canvas, loss_text, (start_x, start_y + 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)

        epochs_text = f"Epochs trained: {self.trainer.outputs['epochs']}"
        cv2.putText(self.canvas, epochs_text, (start_x, start_y + 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)


        cv2.putText(self.canvas, "Probabilities", (start_x, start_y + 330), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,), 2)

        if self.probs:
            pred_text = f"Your probably looking at a {self.probs.best_class()}: {self.probs.best_probability():.2f}"
            cv2.putText(self.canvas, pred_text, (start_x, start_y + 360), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)

            for i in range(10):
                i_text = f"{i}: {self.probs.probs[i]:.2f}"
                cv2.putText(self.canvas, i_text, (start_x, start_y + 390 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,), 1)



    def handleDrawing(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.drawing:
                self.prev_img = self.img.copy()
            self.drawing = True
            self.ix, self.iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            cv2.line(self.img, (self.ix, self.iy), (x, y), 255, 35)
            self.ix, self.iy = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            cv2.line(self.img, (self.ix, self.iy), (x, y), 255, 35)

            self.check_prediction()

    def check_prediction(self):
        check_img = convert_image(self.img)

        ypos = self.canvas.shape[0] - 48
        xpos = self.canvas.shape[1] - 32
        self.canvas[ypos:ypos+48, xpos:xpos+32] = check_img

        check_img = check_img.astype("float32") / 255.0 # Normalize
        check_img = torch.from_numpy(check_img) # Convert to tensor
        check_img = check_img.unsqueeze(0).unsqueeze(0) # Add batch and channel dimensions

        self.probs = self.trainer.predict(check_img) # Get probabilities from the model

    def handleInput(self):
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to exit
            return "exit"

        if key == ord('c'):  # 'c' to clear the canvas
            self.canvas.fill(self.base_color)
            self.img.fill(0)
            self.probs = None

        # if key == ord('s'):  # 's' to save the drawing
        ord_tuple = tuple(ord(str(i)) for i in range(10))
        if self.training_mode and key in ord_tuple:
            if np.all(self.img == 0):
                return
            new_img = convert_image(self.img)

            nr = chr(key)
            index = count_files(nr, data_folder)
            cv2.imwrite(f"{data_folder}/data{nr}_{index}.png", new_img)
            self.img.fill(0)
        
        if key == ord('z'): # 'z' to undo the last stroke
            self.img = self.prev_img.copy()

        if key == ord('t'): 
            self.trainer.train(epochs=1)
        if key == ord('y'): 
            self.trainer.train(epochs=20)

        try:
        # handle closing of window
            if cv2.getWindowProperty("Draw", cv2.WND_PROP_VISIBLE) < 1:
                return "exit"
        except:
            return "exit"
