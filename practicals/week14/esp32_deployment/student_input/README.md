# Student model input

The bundle already contains the course checkpoint and a compact calibration
set. Students only need this folder when they want to substitute their own
detector and calibration YAML. Place them here, or provide their paths directly
to `scripts/prepare_student_model.py`:

```text
student_input/
├── my_colony_model.pt
└── colonies.yaml
```

The checkpoint must be a YOLO object-detection model for the same one-class task
expected by the firmware: class `0`, named `colony`. The YAML must point to
representative calibration images. Use images with similar lighting, framing,
focus, and plate appearance to the images expected by the camera.

Do not place the raw training dataset in the Git repository. Keep it local and
pass its YAML path to the conversion script.
