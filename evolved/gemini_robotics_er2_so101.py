class Program:
    def __init__(self):
        self.state = "START"
        self.cube_xyz = None
        self.target_xyz = None

    def set_task(self, instruction, obs, vision):
        self.state = "START"
        self.target_xyz = obs.get("target_place_xyz", [0.15, 0.12, 0.025])

    def _clip_xyz(self, xyz):
        x = max(0.08, min(0.42, xyz[0]))
        y = max(-0.22, min(0.16, xyz[1]))
        z = max(0.0, min(0.22, xyz[2]))
        return [x, y, z]

    def get_action(self):
        if self.state == "START":
            return {"control": "gripper", "value": 1.0, "note": "Opening gripper to start"}
        
        elif self.state == "DETECT_AND_MOVE_ABOVE":
            if self.cube_xyz is None:
                return {"control": "done", "note": "Failed to find cube"}
            target = self._clip_xyz([self.cube_xyz[0], self.cube_xyz[1], 0.08])
            return {"control": "move", "xyz": target, "note": "Moving above cube"}

        elif self.state == "GO_DOWN":
            target = self._clip_xyz([self.cube_xyz[0], self.cube_xyz[1], 0.00])
            return {"control": "move", "xyz": target, "note": "Lowering to grasp cube"}

        elif self.state == "GRASP":
            return {"control": "gripper", "value": -1.0, "note": "Grasping red cube"}

        elif self.state == "LIFT":
            target = self._clip_xyz([self.cube_xyz[0], self.cube_xyz[1], 0.08])
            return {"control": "move", "xyz": target, "note": "Lifting red cube"}

        elif self.state == "MOVE_TO_TARGET":
            target = self._clip_xyz([self.target_xyz[0], self.target_xyz[1], 0.08])
            return {"control": "move", "xyz": target, "note": "Moving to target position"}

        elif self.state == "GO_DOWN_PLACE":
            target = self._clip_xyz([self.target_xyz[0], self.target_xyz[1], 0.025])
            return {"control": "move", "xyz": target, "note": "Lowering to place cube"}

        elif self.state == "RELEASE":
            return {"control": "gripper", "value": 1.0, "note": "Releasing gripper"}

        elif self.state == "LIFT_AFTER_PLACE":
            target = self._clip_xyz([self.target_xyz[0], self.target_xyz[1], 0.08])
            return {"control": "move", "xyz": target, "note": "Lifting gripper after place"}

        elif self.state == "DONE":
            return {"control": "done", "note": "Task complete"}

        return {"control": "done"}

    def update_step(self, outcome, obs, vision):
        rgb = obs["cameras"]["workspace"]["rgb"]
        
        if self.state == "START":
            # Detect red cube
            detections = vision.detect(rgb, ["red cube"])
            if detections:
                centroid = detections[0]["centroid"]
                xy = vision.pixel_to_robot_xy(centroid[0], centroid[1], height_m=0.024)
                self.cube_xyz = [xy[0], xy[1], 0.024]
                self.state = "DETECT_AND_MOVE_ABOVE"
            else:
                self.state = "DONE" # No cube detected, terminate safely

        elif self.state == "DETECT_AND_MOVE_ABOVE":
            self.state = "GO_DOWN"

        elif self.state == "GO_DOWN":
            self.state = "GRASP"

        elif self.state == "GRASP":
            # Determine if grasp succeeded from outcome telemetry
            holding = outcome.get("holding", False)
            if holding or obs["tcp"]["holding"]:
                self.state = "LIFT"
            else:
                self.state = "START" # Retry if the grasp failed

        elif self.state == "LIFT":
            self.state = "MOVE_TO_TARGET"

        elif self.state == "MOVE_TO_TARGET":
            self.state = "GO_DOWN_PLACE"

        elif self.state == "GO_DOWN_PLACE":
            self.state = "RELEASE"

        elif self.state == "RELEASE":
            self.state = "LIFT_AFTER_PLACE"

        elif self.state == "LIFT_AFTER_PLACE":
            self.state = "DONE"
