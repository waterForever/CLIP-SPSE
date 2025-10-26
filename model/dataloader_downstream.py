from torch.utils.data import Dataset, DataLoader
from clip import tokenize
from PIL import Image
import json
from transformers import BertTokenizer
import torch
import os
from easydict import EasyDict as edict
import numpy as np
from datasets import load_from_disk

class Pairs(Dataset):
    def __init__(self, data_path, transform=None):
        self.dataset = load_from_disk(data_path)['test']
        self.data_path = data_path
        if "inpaintCOCO" in self.data_path:
            self.collapsed_tags = self.dataset['concept']
        else:
            self.collapsed_tags = self.dataset['collapsed_tag']
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        if self.transform is not None:
            if "inpaintCOCO" in self.data_path:
                image = self.transform(example["coco_image"])
                inpaint_image = self.transform(example["inpaint_image"])
                coco_caption = tokenize(example["coco_caption"], truncate=True)
                inpaint_caption = tokenize(example["inpaint_caption"], truncate=True)
                concept = example["concept"]
            else:
                image = self.transform(example["image_0"])
                inpaint_image = self.transform(example["image_1"])
                coco_caption = tokenize(example["caption_0"], truncate=True)
                inpaint_caption = tokenize(example["caption_1"], truncate=True)
                concept = example["collapsed_tag"]
        return {
            "coco_image": image,
            "inpaint_image": inpaint_image,
            "coco_caption": coco_caption,
            "inpaint_caption": inpaint_caption,
            "concept": concept
        }

class VG_Relation(Dataset):
    def __init__(self, transform = None):
        self.transform = transform
        self.length = 5
        self.padding_num = 6
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.root_dir = ""
        
        with open("", "r") as f:
            self.dataset = json.load(f)
        self.all_relations = list()
        for item in self.dataset:
            item["image_path"] = os.path.join(self.root_dir, item["image_path"])
            self.all_relations.append(item["relation_name"])
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):    
        rel = self.dataset[index]

        image = Image.open(rel["image_path"]).convert('RGB')    

        image = image.crop((rel["bbox_x"], rel["bbox_y"], rel["bbox_x"]+rel["bbox_w"], rel["bbox_y"]+rel["bbox_h"]))
        
        if self.transform is not None:
            image = self.transform(image)
        

        caption = rel["true_caption"]
        reversed_caption = rel["false_caption"]   

        triples = rel['true_triples']
        head_inputs, relation_inputs, tail_inputs, attention_mask = self.get_triple_token_infor(triples)


        reversed_triples = rel['false_triples']
        reversed_head_inputs, reversed_relation_inputs, reversed_tail_inputs, reversed_attention_mask = self.get_triple_token_infor(reversed_triples)

        item = edict({"image_options": [image], 
                      "caption_options": [reversed_caption, caption], 
                      "relation": rel["relation_name"],
                      "head_inputs": head_inputs,
                      "relation_inputs": relation_inputs,
                      "tail_inputs": tail_inputs,
                      "attention_mask": attention_mask,
                      "reversed_head_inputs": reversed_head_inputs,
                      "reversed_relation_inputs": reversed_relation_inputs,
                      "reversed_tail_inputs": reversed_tail_inputs,
                      "reversed_attention_mask": reversed_attention_mask})
        return item

    def get_triple_token_infor(self, triples):
        head_word_list = list()
        relation_word_list = list()
        tail_word_list = list()

        if len(triples) > 0:
            for triple in triples:
                if len(head_word_list) < self.padding_num:
                    head_word_list.append(triple[0])
                    relation_word_list.append(triple[1])
                    tail_word_list.append(triple[2])
                

        token_type_ids = torch.zeros([1,self.padding_num], dtype=int)

        if len(head_word_list) > 0:
            attention_mask = torch.cat((torch.ones([1, len(head_word_list)], dtype=int), torch.zeros([1, self.padding_num-len(head_word_list)], dtype=int)), dim=1)
        else:
            attention_mask = torch.zeros([1, self.padding_num], dtype=int)
        

        for i in range(self.padding_num - len(head_word_list)):
            head_word_list.append('')
            relation_word_list.append('')
            tail_word_list.append('')
        
        head_inputs = self.tokenizer.batch_encode_plus(
            head_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding = "max_length",
            return_tensors="pt",
            truncation=True
        )
        relation_inputs = self.tokenizer.batch_encode_plus(
            relation_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding = "max_length",
            return_tensors="pt",
            truncation=True
        )
        tail_inputs = self.tokenizer.batch_encode_plus(
            tail_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding = "max_length",
            return_tensors="pt",
            truncation=True
        )
        return head_inputs, relation_inputs, tail_inputs, attention_mask


class VG_Attribution(Dataset):
    def __init__(self, data_path=None, transform=None, neg_text_count=3, neg_image_count=3):

        self.transform = transform
        self.length = 5
        self.padding_num = 6
        self.padding_num_image = 3
        self.max_negimage_num = neg_image_count
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        if 'adjchange' in data_path:
            self.root_dir = '/'
            self.preprocessed_data_dir = "/"
        else:
            self.root_dir = ""
            self.preprocessed_data_dir = ""
        self.data_path = data_path
        
        with open(self.data_path, "r") as f:
            self.dataset = json.load(f)
        # 加载预处理 JSON 文件
        for item in self.dataset:
            item["image_path"] = os.path.join(self.root_dir, item["image_path"])
            if "inpaint_image_path" in item and len(item["inpaint_image_path"]) > 0:
                item["inpaint_image_path"] = [os.path.join(self.root_dir, i) for i in item["inpaint_image_path"]]
        if 'adjchange' not in data_path:
            self.all_attributes = [f"{item['attributes'][0]}_{item['attributes'][1]}" for item in self.dataset]

    def __len__(self):
        return len(self.dataset)


    def get_triple_token_infor(self, triples):

        head_word_list = list()
        relation_word_list = list()
        tail_word_list = list()

        if len(triples) > 0:
            for triple in triples:
                if len(head_word_list) < self.padding_num:
                    head_word_list.append(triple[0])
                    relation_word_list.append(triple[1])
                    tail_word_list.append(triple[2])

        token_type_ids = torch.zeros([1, self.padding_num], dtype=int)

        if len(head_word_list) > 0:
            attention_mask = torch.cat((torch.ones([1, len(head_word_list)], dtype=int),
                                        torch.zeros([1, self.padding_num - len(head_word_list)], dtype=int)), dim=1)
        else:
            attention_mask = torch.zeros([1, self.padding_num], dtype=int)

        for i in range(self.padding_num - len(head_word_list)):
            head_word_list.append('')
            relation_word_list.append('')
            tail_word_list.append('')

        head_inputs = self.tokenizer.batch_encode_plus(
            head_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
            truncation=True
        )
        relation_inputs = self.tokenizer.batch_encode_plus(
            relation_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
            truncation=True
        )
        tail_inputs = self.tokenizer.batch_encode_plus(
            tail_word_list,
            max_length=self.length,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="pt",
            truncation=True
        )
        return head_inputs, relation_inputs, tail_inputs, attention_mask

    def load_image_triple_features(self, npz_file, padding_num=3):
        object_head_features = []
        object_relations = []
        object_tail_features = []
        types = []
        object_features = []
        attention_masks = []  # 可选，用于标记有效样本

        data = np.load(npz_file, allow_pickle=True)
        data_type = data['type'].item()

        if data_type == "triple":
            num_triples = min(len(data['head_features']), padding_num)
            for i in range(padding_num):
                if i < num_triples:
                    object_head_features.append(data['head_features'][i])
                    object_relations.append(data['relations'][i])
                    object_tail_features.append(data['tail_features'][i])
                    types.append("triple")
                    object_features.append(np.zeros(1024))
                    attention_masks.append(1)
                else:
                    object_head_features.append(np.zeros(1024))
                    object_relations.append("")
                    object_tail_features.append(np.zeros(1024))
                    types.append("padding")
                    object_features.append(np.zeros(1024))
                    attention_masks.append(0)
        else:  # "single"
            num_objects = min(len(data['object_features']), padding_num)
            for i in range(padding_num):
                if i < num_objects:
                    object_features.append(data['object_features'][i])
                    object_head_features.append(np.zeros(1024))
                    object_relations.append("")
                    object_tail_features.append(np.zeros(1024))
                    types.append("single")
                    attention_masks.append(1)
                else:
                    object_features.append(np.zeros(1024))
                    object_head_features.append(np.zeros(1024))
                    object_relations.append("")
                    object_tail_features.append(np.zeros(1024))
                    types.append("padding")
                    attention_masks.append(0)

        # 转换为 Tensor
        object_head_features = torch.tensor(np.array(object_head_features), dtype=torch.float32)
        object_tail_features = torch.tensor(np.array(object_tail_features), dtype=torch.float32)
        object_features = torch.tensor(np.array(object_features), dtype=torch.float32)
        attention_masks = torch.tensor(attention_masks, dtype=torch.int32)

        return object_head_features, object_relations, object_tail_features, types, object_features, attention_masks


    def __getitem__(self, index):
        scene = self.dataset[index]
        image_id = scene["image_id"]

        file_path = os.path.join(self.preprocessed_data_dir, f"{image_id}.npz")

        padding_num = self.padding_num_image
        default_features = torch.zeros(padding_num, 1024)
        default_relations = [""] * padding_num
        default_types = ["padding"] * padding_num
        default_masks = torch.zeros(padding_num, dtype=torch.int32)


        if os.path.exists(file_path):
            try:
                object_head_features, object_relations, object_tail_features, types, object_features, image_attention_masks = self.load_image_triple_features(file_path,padding_num=3)
            except Exception as e:
                object_head_features = default_features
                object_relations = default_relations
                object_tail_features = default_features
                types = default_types
                object_features = default_features
                image_attention_masks = default_masks
        else:

            object_head_features = default_features
            object_relations = default_relations
            object_tail_features = default_features
            types = default_types
            object_features = default_features
            image_attention_masks = default_masks


        image = Image.open(scene["image_path"]).convert('RGB')
        neg_images = []

        if "train" in self.data_path and "inpaint_image_path" in scene:
            for in_image in scene["inpaint_image_path"]:
                if len(neg_images) < self.max_negimage_num:
                    if os.path.exists(in_image):
                        neg_images.append(Image.open(in_image).convert('RGB'))
                else:
                    break
            while len(neg_images) < self.max_negimage_num:
                neg_images.append(Image.new('RGB', image.size, (0, 0, 0)))
        else:

            neg_images = [Image.new('RGB', image.size, (0, 0, 0)) for _ in range(self.max_negimage_num)]

        if self.root_dir != '':
            image = image.crop((scene["bbox_x"], scene["bbox_y"], scene["bbox_x"] + scene["bbox_w"], scene["bbox_y"] + scene["bbox_h"]))
                    
        if self.transform is not None:
            image = self.transform(image)
            neg_images_list = [self.transform(img) for img in neg_images]


            true_caption = scene["true_caption"]
            false_caption = scene["false_caption"]
            if "train" in self.data_path:
                true_caption = tokenize(true_caption, truncate=True)
                false_caption = tokenize(false_caption, truncate=True)

            # step3
            triples = scene['true_triples']
            head_inputs, relation_inputs, tail_inputs, attention_mask = self.get_triple_token_infor(triples)

            reversed_triples = scene['false_triples']
            reversed_head_inputs, reversed_relation_inputs, reversed_tail_inputs, reversed_attention_mask = self.get_triple_token_infor(
                reversed_triples)


        item = edict({"image_options": [image],
                      "neg_image_options": neg_images_list,
                      "caption_options": [false_caption, true_caption], 
                      "relation": "attribution",
                      "head_inputs": head_inputs,
                      "relation_inputs": relation_inputs,
                      "tail_inputs": tail_inputs,
                      "attention_mask": attention_mask,
                      "reversed_head_inputs": reversed_head_inputs,
                      "reversed_relation_inputs": reversed_relation_inputs,
                      "reversed_tail_inputs": reversed_tail_inputs,
                      "reversed_attention_mask": reversed_attention_mask,
                      "object_head": object_head_features,
                      "object_relation": object_relations,
                      "object_tail": object_tail_features,
                      "types": types,
                      "object_features": object_features,
                      "image_attention_mask": image_attention_masks
                      }
                     )

        return item
    