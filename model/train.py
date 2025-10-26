import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from utils import get_args, set_manualSeed, image_transform, WinoLoss, MarginLoss
from dataloader import CoCoDataset_aug_update
from dataloader_downstream import VG_Relation, VG_Attribution, Pairs
from clip import load
from model import triple_Transformer, VisualTextTripleTransformer
from eval import val_coco_large, test_vg_relation, test_vg_attribution, test_Pairs, eval_coco_large
import wandb
import json
import os

args = get_args()
set_manualSeed(args)

idx2id = dict()
with open("", "r") as f:
    infomation = json.load(f)
for idx, item in enumerate(infomation):
    id = item['id']
    idx2id[idx] = id

# CLIP
clip_model, preprocess = load("ViT-B/32", jit=False)
clip_model = clip_model.cuda()


myTransformer = triple_Transformer().cuda()
visualTransformer = VisualTextTripleTransformer().cuda()

train_vg_dataset = VG_Attribution(data_path=args.train_path, transform =image_transform(), neg_text_count=args.neg_text_count, neg_image_count=args.neg_image_count)
train_vg_dataloader = DataLoader(train_vg_dataset, num_workers=8, batch_size=args.batch_size, shuffle=True)

loss = MarginLoss(margin=0.1)
loss_hingo = WinoLoss(margin=0.1)

optimizer = torch.optim.AdamW([
                                {'params': clip_model.parameters()},
                                {'params': myTransformer.parameters(),
                                 "params": visualTransformer.parameters()},
                                ], lr=args.lr, weight_decay=args.weight_decay)

best_acc_test_attribution = 0
best_acc_test_relation = 0
best_group_acc_inpaintCOCO = 0
best_group_acc_winoground = 0

for epoch in range(10):
    clip_model.train()
    myTransformer.train()
    visualTransformer.train()
    os.makedirs('checkpoints', exist_ok=True)
    for i, batch in enumerate(tqdm(train_vg_dataloader, total=len(train_vg_dataloader))):
        if i > 0 and i % 1000 == 0:
            torch.save(clip_model, '')
            t1, t5, t10, i1, i5, i10 = eval_coco_large(clip_model, myTransformer, visualTransformer, test_dataloader, idx2id, args, isVisual=True)
            wandb.log({"TextRank1": t1})
            wandb.log({"TextRank5": t5})
            wandb.log({"TextRank10": t10})
            wandb.log({"ImageRank1": i1})
            wandb.log({"ImageRank5": i5})
            wandb.log({"ImageRank10": i10})

            
        # train
        clip_model.train()
        myTransformer.train()
        visualTransformer.train()
        optimizer.zero_grad()

        img = batch["image_options"][0].cuda()
        false_imgs = []
        for n_image in batch["neg_image_options"]:
            false_imgs.append(n_image.cuda())
        text_true = batch["caption_options"][1].squeeze(1).cuda()
        text_false = batch["caption_options"][0].squeeze(1).cuda()
        attention_mask = batch["attention_mask"].cuda()
        reversed_attention_mask = batch["reversed_attention_mask"].cuda()


        knowledge_emb = myTransformer(batch["head_inputs"], batch["relation_inputs"], batch["tail_inputs"], 0,
                                      attention_mask)
        knowledge_emb = knowledge_emb / knowledge_emb.norm(dim=1, keepdim=True)
        logit_img2text, text_features, image_features = clip_model(img, text_true)
        merge_text_features = text_features + knowledge_emb * args.knowledge_weight
        image_knowledge_emb = visualTransformer(batch["object_head"],batch["object_relation"], batch["object_tail"], batch["types"], batch["object_features"], batch["image_attention_mask"])
        image_knowledge_emb = image_knowledge_emb / (image_knowledge_emb.norm(dim=1, keepdim=True) + 1e-8)
        merge_image_features = image_features + image_knowledge_emb * args.vision_knowledge_weight

        reversed_logit_img2text, neg_text_features, reversed_image_features = clip_model(img, text_false)
        
        if epoch == 0 and i < 100:
            hingo_loss = loss_hingo(merge_image_features, merge_text_features, 1, False)
        else:
            hingo_loss = loss_hingo(merge_image_features, merge_text_features, 1, True)

        neg_loss = loss(image_features, text_features, neg_text_features, 1) * args.neg_loss_weight
        neg_loss_total = 0.0
        num_neg_imgs = len(false_imgs)
        for neg_image in false_imgs:
            _, reversed_text_features, neg_image_features = clip_model(neg_image, text_true)
            neg_loss_total += loss(text_features, image_features, neg_image_features, 1) * args.neg_loss_weight

        neg_loss = neg_loss + (neg_loss_total / (num_neg_imgs + 1e-8))

        total_loss = hingo_loss + 0.5 * neg_loss
        total_loss.backward()
        optimizer.step()
        print(i)
        if i % 50 == 0:
            print('Epoch:{},  step:{},  loss:{}'.format(epoch, i, total_loss.item()))
            print('Epoch:{},  step:{},  loss:{}'.format(epoch, i, hingo_loss.item()))
            print('Epoch:{},  step:{},  loss:{}'.format(epoch, i, neg_loss.item()))
            wandb.log({"Loss": total_loss.item()})
            
    print('----------------------this is{}_th epoch----------------------------'.format(epoch))




