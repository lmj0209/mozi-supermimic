| job | motion | iters | seed | stress | failing scenarios | nominal MAE (rad) | held-out seeds 13/13 | policy.onnx SHA256 |
|---|---|---|---|---|---|---|---|---|
| train_single | hiphop_dance | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0427 | - | `9e4b705279bbec0d…` |
| train_queue1 | train_v11_9 | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0461 | - | `a074d50ca9d6dbeb…` |
| train_queue2 | hiphop_dance | 8000 | 42 | 13/13 | - | 0.0451 | 5/5 | `5e5ec1e58bf5cac7…` |
| train_queue3 | hiphop_dance | 5000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0500 | - | `839adb367f77eeef…` |
| train_queue4 | jazz_dance | 10000 | 42 | 11/13 | S3d_real_combo_tilt, S3e_real_hip_splay | 0.0307 | - | `de0f4cf759e0520f…` |
| train_freestyle_dance_10000 | freestyle_dance | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0457 | - | `73645f52182355a4…` |
| train_waacking_dance_10000 | waacking_dance | 10000 | 42 | 13/13 | - | 0.0356 | 5/5 | `8aab44febc262f50…` |
| train_popping_dance_10000 | popping_dance | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0404 | - | `50f2b94e32cfc6d7…` |
| train_gouxiong_duosuomao_10000 | gouxiong_duosuomao | 10000 | 42 | 13/13 | - | 0.0476 | 5/5 | `9927dcff18576514…` |
| train_langzi_tiqiu_10000 | langzi_tiqiu | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0494 | - | `c3bd38338aa06682…` |
| train_shanshenbu_10000 | shanshenbu | 10000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0392 | - | `63f6f902b42fbcd6…` |
| train_yaotouhuangnao_10000 | yaotouhuangnao | 10000 | 42 | 13/13 | - | 0.0447 | 5/5 | `999b27d2edb2ffe9…` |
| train_train_v11_9_9000 | train_v11_9 | 9000 | 42 | 12/13 | S3d_real_combo_tilt | 0.0594 | - | `7c5bd08f0e033b8d…` |
| train_jazz_dance_8000 | jazz_dance | 8000 | 42 | 13/13 | - | 0.0330 | 2/5 | `4baf4e4908b64821…` |
| train_freestyle_dance_9000 | freestyle_dance | 9000 | 42 | 0/13 | S1_nominal_p12_24ms, S1b_fast_p12_16ms, S2_unoq_40ms_drop12, S3_hw_mismatch_slop_lowv, S3b_real_soft_legs_com, S3c_hardfloor_inertia_tilt, S3d_real_combo_tilt, S3e_real_hip_splay, S4a_slippery_floor, S4b_sticky_floor, S5_sensor_imu_yaw, S5b_real_jvel_8p4v_yaw25, S6_coldstart_push | 0.1779 | - | `5b9dafee57a5386e…` |
| train_popping_dance_5000 | popping_dance | 5000 | 42 | 13/13 | - | 0.0621 | 5/5 | `77c751aadd1aff35…` |
| train_shanshenbu_9000 | shanshenbu | 9000 | 42 | 13/13 | - | 0.0401 | - | `44fab7aec47f1eca…` |
| train_langzi_tiqiu_9000_seed1 | langzi_tiqiu | 9000 | 1 | 0/13 | S1_nominal_p12_24ms, S1b_fast_p12_16ms, S2_unoq_40ms_drop12, S3_hw_mismatch_slop_lowv, S3b_real_soft_legs_com, S3c_hardfloor_inertia_tilt, S3d_real_combo_tilt, S3e_real_hip_splay, S4a_slippery_floor, S4b_sticky_floor, S5_sensor_imu_yaw, S5b_real_jvel_8p4v_yaw25, S6_coldstart_push | 0.1446 | - | `f49def520fb6dfbf…` |
| train_langzi_tiqiu_8000_seed1 | langzi_tiqiu | 8000 | 1 | 12/13 | S3d_real_combo_tilt | 0.0500 | - | `3337d570ac2c29dc…` |
| train_freestyle_dance_10000_seed1 | freestyle_dance | 10000 | 1 | 0/13 | S1_nominal_p12_24ms, S1b_fast_p12_16ms, S2_unoq_40ms_drop12, S3_hw_mismatch_slop_lowv, S3b_real_soft_legs_com, S3c_hardfloor_inertia_tilt, S3d_real_combo_tilt, S3e_real_hip_splay, S4a_slippery_floor, S4b_sticky_floor, S5_sensor_imu_yaw, S5b_real_jvel_8p4v_yaw25, S6_coldstart_push | 0.2143 | - | `556251e4352da9e8…` |
| train_freestyle_dance_10000_seed2 | freestyle_dance | 10000 | 2 | 13/13 | - | 0.0453 | - | `e8479dd23f225d1e…` |
| train_jazz_dance_8000_seed1 | jazz_dance | 8000 | 1 | 12/13 | S3d_real_combo_tilt | 0.0354 | - | `1a6e719251389ec4…` |
| train_hiphop_dance_8000_seed1 | hiphop_dance | 8000 | 1 | 13/13 | - | 0.0448 | - | `eb78cd89407ba741…` |
| train_hiphop_dance_8000_seed2 | hiphop_dance | 8000 | 2 | 13/13 | - | 0.0456 | - | `af04f359177f7918…` |
| train_train_v11_9_9000_seed1 | train_v11_9 | 9000 | 1 | 12/13 | S3d_real_combo_tilt | 0.0671 | - | `91dd17b83dbc919b…` |
| train_train_v11_9_20000 | train_v11_9 | 20000 | 42 | 11/13 | S3d_real_combo_tilt, S3e_real_hip_splay | 0.0413 | - | `fcbc424056ff8110…` |
| train_langzi_tiqiu_10000_seed2 | langzi_tiqiu | 10000 | 2 | 13/13 | - | 0.0423 | - | `8988f609f9272984…` |
