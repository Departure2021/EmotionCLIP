import argparse
import yaml
import os
import torch
import numpy as np
from torch import nn
import clip
from sklearn.model_selection import train_test_split
from datasets import utils
from modules.ViViTEmotionNet import create_model
from utils.trainer import Trainer
from utils.tools import *
import pprint

class TextCLIP(nn.Module):
	def __init__(self, model):
		super(TextCLIP, self).__init__()
		self.model = model

	def forward(self, text):
		return self.model.encode_text(text)


class ImageCLIP(nn.Module):
	def __init__(self, model):
		super(ImageCLIP, self).__init__()
		self.model = model

	def forward(self, image):
		return self.model.encode_image(image)

def main():
	datasets_type = "SEED"
	parser = argparse.ArgumentParser()
	if datasets_type == "SEED":
		parser.add_argument('--config', '-cfg', default='./configs/SEED_train.yaml')

	else:
		parser.add_argument('--config', '-cfg', default='./configs/SEED_IV_train.yaml')
	args = parser.parse_args()
	with open(args.config, 'r') as f:
		config = yaml.load(f, Loader=yaml.CLoader)
	pp = pprint.PrettyPrinter(indent=4)
	#pp.pprint(config)

	utils.seed_torch(config['random_seed'])

	subjectId, sessionId = 4, -1

	config['data']['datasets_path'] = "E:/Datasets/SEED_depsd_2S4F6B_welch_1024_v3"

	train_npy_path_list, test_npy_path_list = utils.get_subject_train_test_filets_path(config['data']['datasets_path'], subjectId=subjectId, test_sessionId=sessionId)
	#train_npy_path_list, _ = utils.get_train_test_filets_path(config['data']['datasets_path'])

	train_path_list, test_path_list = train_test_split(train_npy_path_list, random_state=config['random_seed'],
													   test_size=0.2)

	device = "cuda" if torch.cuda.is_available() else "cpu"
	model_clip, preprocess = clip.load("./clip_weights/ViT-B-16.pt", device=device)

	model_image = create_model(config)
	model_image = ImageCLIP(model_image)

	#print(model_image)

	parameters_image = filter(lambda p: p.requires_grad, model_image.parameters())
	parameters_image = sum([np.prod(p.size()) for p in parameters_image]) / 1_000_000
	print('model_image Trainable Parameters: %.3fM' % parameters_image)

	model_text = TextCLIP(model_clip)
	#print(model_text)

	parameters_text = filter(lambda p: p.requires_grad, model_text.parameters())
	parameters_text = sum([np.prod(p.size()) for p in parameters_text]) / 1_000_000
	print('parameters_text Trainable Parameters: %.3fM' % parameters_text)
	print('Total Trainable Parameters: %.3fM' % (parameters_image + parameters_text))

	# 加载预训练好的模型
	if config['pretrain']:
		if os.path.isfile(config['pretrain']):
			print(("=> loading checkpoint '{}'".format(config['pretrain'])))
			checkpoint = torch.load(config['pretrain'], map_location='cuda:0')
			#model_text.load_state_dict(checkpoint['model_text_state_dict'])
			#model_image.load_state_dict(checkpoint['ViViTEmotion_state_dict'])
			model_image.load_state_dict(checkpoint['model_state_dict'], strict=False)
			#del checkpoint
		else:
			print(("=> no checkpoint found at '{}'".format(config.pretrain)))

	os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu_device_id']
	device_ids = [i for i in range( (len(config['gpu_device_id']) - 1) // 2 + 1 )]
	model_image = nn.DataParallel(model_image, device_ids=device_ids).cuda()
	model_text = nn.DataParallel(model_text, device_ids=device_ids).cuda()

	convert_models_to_fp32(model_text)
	convert_models_to_fp32(model_image)

	trainer = Trainer(config=config,
					  train_data_list=train_path_list,
					  val_data_list=test_path_list,
					  workers=8,
					  model_clip=model_clip,
					  model_image=model_image,

					  save_result_path=f"./{datasets_type}_train_result/feature_subject_{subjectId}_{config['network']['feature']}",
					  )
	trainer.testing()

	print(f"Testing end.")


if __name__ == '__main__':
	main()
