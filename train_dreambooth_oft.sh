eps=6e-5
r=4

# Define the unique_token, class_tokens, and subject_names
unique_token="qwe"
class_token="toy"
instance_prompt="a photo of ${unique_token} ${class_token}"

accelerate launch train_dreambooth_oft.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5"  \
  --instance_data_dir="./dataset/robot_toy" \
  --output_dir="./output_oft/" \
  --instance_prompt="$instance_prompt" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=6e-5 \
  --lr_warmup_steps=0 \
  --max_train_steps=2 \
  --seed="0" \
  --eps=$eps \
  --r=$r \
  --coft
