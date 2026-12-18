class Program:
    def __init__(self):
        self.state = "INIT_OPEN"
        self.pen_pos = None
        self.holder_pos = None
        self.grasp_roll = 0.0
        self.step_counter = 0

    def set_task(self, instruction, obs, vision):
        pass

    def get_action(self):
        self.step_counter += 1
        if self.state == "INIT_OPEN":
            return {"control": "gripper", "value": 1.0, "note": "Opening gripper before pickup"}
        
        elif self.state == "DETECT_PEN":
            return {"control": "move", "xyz": [self.pen_pos[0], self.pen_pos[1], 0.08], "roll_delta_deg": self.grasp_roll, "note": "Hovering above pen"}
            
        elif self.state == "DESCEND_PEN":
            return {"control": "move", "xyz": [self.pen_pos[0], self.pen_pos[1], 0.002], "roll_delta_deg": self.grasp_roll, "note": "Descending to grasp pen"}
            
        elif self.state == "GRASP_PEN":
            return {"control": "gripper", "value": -1.0, "note": "Grasping pen"}
            
        elif self.state == "LIFT_PEN":
            return {"control": "move", "xyz": [self.pen_pos[0], self.pen_pos[1], 0.165], "roll_delta_deg": self.grasp_roll, "note": "Lifting pen high"}
            
        elif self.state == "DETECT_HOLDER":
            return {"control": "move", "xyz": [self.holder_pos[0], self.holder_pos[1], 0.165], "note": "Moving above holder"}
            
        elif self.state == "ALIGN_TILT":
            return {"control": "move_tilted", "xyz": [self.holder_pos[0], self.holder_pos[1], 0.145], "tilt_deg": 45.0, "roll_delta_deg": 85.0, "note": "Inserting with tilt"}
            
        elif self.state == "RELEASE":
            return {"control": "gripper", "value": 1.0, "note": "Releasing pen"}

        elif self.state == "SHAKE":
            return {"control": "move_tilted", "xyz": [self.holder_pos[0], self.holder_pos[1], 0.145], "tilt_deg": 45.0, "roll_delta_deg": -30.0, "note": "Wiggling wrist to release snagged clip"}
            
        elif self.state == "RETRACT":
            return {"control": "move", "xyz": [self.holder_pos[0], self.holder_pos[1], 0.175], "note": "Retracting gripper cleanly"}
            
        else:
            return {"control": "done"}

    def update_step(self, outcome, obs, vision):
        rgb = obs["cameras"]["workspace"]["rgb"]
        
        if self.state == "INIT_OPEN":
            detections = vision.detect(rgb, ["black pen"])
            if detections:
                det = detections[0]
                row, col = det["centroid"]
                box = det.get("mask_box", det.get("box", [0, 0, 0, 0]))
                dy = box[2] - box[0]
                dx = box[3] - box[1]
                # Adjust grip orientation dynamically based on aspect ratio
                self.grasp_roll = 90.0 if dy > dx else 0.0
                
                xy = vision.pixel_to_robot_xy(row, col, 0.006)
                self.pen_pos = [max(0.10, min(0.27, xy[0])), max(-0.12, min(0.12, xy[1]))]
                self.state = "DETECT_PEN"
            else:
                self.pen_pos = [0.18, 0.0]
                self.grasp_roll = 0.0
                self.state = "DETECT_PEN"
                
        elif self.state == "DETECT_PEN":
            self.state = "DESCEND_PEN"
            
        elif self.state == "DESCEND_PEN":
            self.state = "GRASP_PEN"
            
        elif self.state == "GRASP_PEN":
            if outcome.get("holding", False) or self.step_counter > 5:
                self.state = "LIFT_PEN"
            else:
                # Retry if holding check failed
                self.state = "INIT_OPEN"
                
        elif self.state == "LIFT_PEN":
            detections = vision.detect(rgb, ["orange cup", "orange pen holder"])
            if detections:
                det = detections[0]
                row, col = det["centroid"]
                xy = vision.pixel_to_robot_xy(row, col, 0.085)
                # Apply the target cavity center shift in +X
                self.holder_pos = [max(0.10, min(0.27, xy[0] + 0.02)), max(-0.12, min(0.12, xy[1]))]
            else:
                self.holder_pos = [0.18, -0.06]
            self.state = "DETECT_HOLDER"
            
        elif self.state == "DETECT_HOLDER":
            self.state = "ALIGN_TILT"
            
        elif self.state == "ALIGN_TILT":
            self.state = "RELEASE"
            
        elif self.state == "RELEASE":
            self.state = "SHAKE"

        elif self.state == "SHAKE":
            self.state = "RETRACT"
            
        elif self.state == "RETRACT":
            self.state = "DONE"
