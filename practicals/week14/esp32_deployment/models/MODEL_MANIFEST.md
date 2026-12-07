# Model manifest

These hashes identify the model files shipped with this deployment bundle.
They are useful for checking that the `.tflite` file and C header came from the
same conversion before flashing.

| File | Size | SHA-256 |
|---|---:|---|
| `best_int8_split_224.tflite` | 2,910,928 bytes | `712FFBD3DFB23B549518756BFFA11CBF70D3F6B643B4A5EBC87FBF14FBB035C0` |
| `best_int8_split_224_model.h` | 18,193,496 bytes | `0F8604D4ED86C297EE4A168C83CDA963E0CCB0C94197CEAD3A38F525E4DCC400` |
| `best_fp16_224.tflite` | 5,297,576 bytes | `127D81FC1285021F4C15ABF4A005641F262FCAE6398564BB42DDD9F3F3C8F29E` |

The INT8 model is the board candidate. The FP16 file is included for desktop
comparison and is not the default firmware artifact.
