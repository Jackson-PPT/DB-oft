MODEL_NAME="runwayml/stable-diffusion-v1-5"

accelerate launch train_dreambooth_oft.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5"  \
  --instance_data_dir="./dataset/robot_toy" \
  --output_dir="./output_oft" \
  --instance_prompt="a photo of qwe toy" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=6e-5 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=2 \
  --seed="0" \
  --eps=6e-5 \
  --r=4 \
  --coft
