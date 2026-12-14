# Plate detector provenance

- File: `license_plate_detector.pt` (6,230,819 bytes)
- Source: `https://github.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/blob/main/INPD_more_accuracy_n.pt`
- Source repository identifies this as its Indian license-plate YOLO detector, distinct from its `yolov8n.pt` vehicle detector.
- Checkpoint SHA-256: `897AD71E4C94CB69AABDB6BA8FBD4BBECFAD239FDE6BC386AE04C650411787B4`
- Runtime inspection with Ultralytics reported task `detect` and class `{0: `number_plate`}`.

## License and provenance note

The source repository includes an Apache-2.0 license. The checkpoint is a trained Ultralytics YOLOv8 model; Ultralytics states its trained YOLO models are AGPL-3.0 by default. The repository does not document the training dataset provenance or a separate checkpoint license. Treat the checkpoint's licensing as requiring review before redistribution or non-educational use; the repository's Apache license alone does not resolve that conflict.

## Limitations

The publisher describes this as Indian plate detection, but this project has not evaluated it on its target traffic footage. Loading the model and its class metadata verifies format compatibility, not detection accuracy.
