#!/bin/bash

# 检查 LOG_PATH 环境变量是否存在且非空
if [ -n "$LOG_PATH" ]; then
    # 如果 LOG_PATH 存在，设置 LOG_DIR 为 ./logs/LOG_PATH
    LOG_DIR="./logs/${LOG_PATH}"
else
    # 如果 LOG_PATH 不存在，使用当前时间创建目录
    CURRENT_TIME=$(date "+%Y-%m-%d_%H:%M:%S")
    LOG_DIR="./logs/${CURRENT_TIME}"
fi

mkdir -p ${LOG_DIR}
export LOG_DIR="$LOG_DIR"

echo "LOG_DIR: $LOG_DIR"

# The parameter settings for the tests presented in this table are as follows:
# (1) Multi-GPU:  14B: --ulysses_size 4/8 --dit_fsdp --t5_fsdp, 
#                 5B: --ulysses_size 4/8 --offload_model True --convert_model_dtype --t5_cpu; 
#     Single-GPU: 14B: --offload_model True --convert_model_dtype, 
#                 5B: --offload_model True --convert_model_dtype --t5_cpu
#     (--convert_model_dtype converts model parameter types to config.param_dtype);
# (2) The distributed testing utilizes the built-in FSDP and Ulysses implementations, with FlashAttention3 deployed on Hopper architecture GPUs;
# (3) Tests were run without the --use_prompt_extend flag;
# (4) Reported results are the average of multiple samples taken after the warm-up phase.

# The resolution settings for the tests presented in this table are as follows:
RESOLUTION_480P="832*480"
RESOLUTION_720P="1280*720"
RESOLUTION=${RESOLUTION_720P}
SAMPLE_STEPS=40
OUTPUT_VIDEO_NAME="output_video.mp4"
MODEL_WEIGHT_DIR="/wk_dir/Wan_Models"
PROMP="Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside."

## Single GPU test for Wan2.2-I2V-A14B
# CUDA_VISIBLE_DEVICES=7 python generate.py \
#   --task i2v-A14B \
#   --size ${RESOLUTION} \
#   --sample_steps ${SAMPLE_STEPS} \
#   --save_file ${LOG_DIR}/${OUTPUT_VIDEO_NAME} \
#   --ckpt_dir ${MODEL_WEIGHT_DIR}/Wan2.2-I2V-A14B \
#   --image examples/i2v_input.JPG \
#   --prompt "${PROMP}" \
#   --offload_model True \
#   --convert_model_dtype
  

## 8-GPUs test for Wan2.2-I2V-A14B
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
  --nproc_per_node=8 generate.py \
  --task i2v-A14B \
  --size ${RESOLUTION} \
  --sample_steps ${SAMPLE_STEPS} \
  --save_file ${LOG_DIR}/${OUTPUT_VIDEO_NAME} \
  --ckpt_dir ${MODEL_WEIGHT_DIR}/Wan2.2-I2V-A14B \
  --image examples/i2v_input.JPG \
  --prompt "${PROMP}" \
  --dit_fsdp \
  --t5_fsdp \
  --ulysses_size 8 \
  --base_seed 20 \
  --log_dir ${LOG_DIR} \
  --redirect 3
  

# test single GPU and 8 GPUs in men_utils.py
# MUSA_VISIBLE_DEVICES=2 python mem_utils.py
# MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 mem_utils.py 



# 检查执行状态
if [ $? -eq 0 ]; then
  echo "任务成功完成! 日志保存至: $LOG_DIR"
else
  echo "任务执行失败! 请检查日志: $LOG_DIR"
fi