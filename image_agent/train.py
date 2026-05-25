import torch
import numpy as np

from .models_t import Detector, save_model, extract_peak
from .utils_t import load_detection_data, accuracy
from . import dense_transforms

# from models_t import Detector, save_model, extract_peak
# from utils_t import load_detection_data, accuracy
# import dense_transforms

import torch.utils.tensorboard as tb


n_epochs = 100 #34 best so far-score 94
batch_size = 32

#DENSE_CLASS_WEIGHTS =[10.0,100.0]
#DENSE_CLASS_DISTRIBUTION = [.90,.90,.90]


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, input, target):
        bceloss = torch.nn.BCEWithLogitsLoss()
        bceloss_val = bceloss(input,target)
        pt = torch.exp(-bceloss)
        loss = (self.alpha[target] * (1 - pt) ** self.gamma * bceloss).mean()
        return loss

transform=dense_transforms.Compose(
                                            [#dense_transforms.RandomHorizontalFlip(),
                                            dense_transforms.ColorJitter(),
                                            dense_transforms.ToTensor(),
                                            dense_transforms.ToHeatmap()
                                            ])

#valid_batch = load_detection_data('data/train', num_workers=0, batch_size=batch_size)
#detect_batch = load_detection_data('data/train', num_workers=0, batch_size=1)

def train(args):
    from os import path
    model = Detector()
    model.train()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    #dense_weight_tensor = torch.Tensor(DENSE_CLASS_WEIGHTS).to(device, dtype=torch.float32)
    #weight = [80,90,75]
    #weight = torch.FloatTensor(weight)
    #weight = weight.to(device)

    weight = 100
    w = torch.ones(1,1,1)
    w = w.to(device)
    w = weight * w
    #loss = torch.nn.BCEWithLogitsLoss(pos_weight=w)
    #loss = FocalLoss(alpha=class_weight)


    model.to(device)
    if args.continue_training:
        from os import path
        model.load_state_dict(torch.load(path.join(path.dirname(path.abspath(__file__)), 'det.th')))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    #scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[12], gamma=0.1)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15,60], gamma=0.1) ##start with lr 0.0001
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2)
    train_logger, valid_logger = None, None
    if args.log_dir is not None:
        train_logger = tb.SummaryWriter(path.join(args.log_dir, 'train'), flush_secs=1)
        valid_logger = tb.SummaryWriter(path.join(args.log_dir, 'valid'), flush_secs=1)

    """
    Your code here, modify your HW3 code
    Hint: Use the log function below to debug and visualize your model
    """
    #print('weight : ', w)
    print('epochs : ', n_epochs)
    print('LR : 0.01 static')

    for epoch in range(n_epochs):
        model.train()
        print('epoch : ', epoch)
        train_batch = load_detection_data('data/junk', num_workers=0, batch_size=batch_size,transform=transform)
        vacc_vals = []
        train_accuracy = []
        i = 0
        for image, label_peak in train_batch:
            image, label_peak = image.to(device, dtype=torch.float32), label_peak.to(device,dtype=torch.float32)
            #print (label_peak)

            o = model(image)
            loss = torch.nn.BCEWithLogitsLoss(reduction='none')
            loss = loss.to(device)
            #print(o.shape)
            #print(label_peak.shape)
            p_o = torch.sigmoid(o * (1 - 2 * label_peak.float()))
            loss_val = (loss(o, label_peak.float()) * p_o).mean() / p_o.mean()
            #print (o)
            #print(label_peak.float())
            #loss_val = loss(o.float(),label_peak.float())
            if ((i % 300) == 0):
                #print('iteration : ', i)
                #print('accuracy : ', acc)
                print('loss_val : ', loss_val)
                #print(label_peak.float())
            i += 1
            #acc = accuracy(o, label_peak)
            #train_accuracy.append(acc.detach().cpu().numpy())
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
        scheduler.step()
        #scheduler.step(np.mean(train_accuracy))
        print('epoch = ', epoch, 'optimizer_lr', optimizer.param_groups[0]['lr'])
    save_model(model)
    model.eval()

    #for it in range(0, len(detect_batch) - 1, 1):
        #detect_data, detect_peak, detect_size = next(iter(detect_batch))
        #detect_data, detect_peak, detect_size = detect_data.to(device), detect_peak.to(device), detect_size.to(device)
        #o=model(detect_data)
        #print('d output',o.shape)
        #o = torch.squeeze(o)
        #print('squeeze',o.shape)
        #torch.stack(list(xx), dim=0)
        #detections = model.detect(o)


    #for valid_data, valid_peak, valid_size in valid_batch:
    #    valid_data, valid_peak, valid_size = valid_data.to(device), valid_peak.to(device), valid_size.to(device)
    #    valid_peak = valid_peak.max(1)[1].type_as(test)
    #    vacc_vals.append(accuracy(model(valid_data), valid_peak).detach().cpu().numpy())
    #avg_vacc = sum(vacc_vals) / len(vacc_vals)
    #print('validation accuracy :', avg_vacc)



def log(logger, imgs, gt_det, det, global_step):
    """
    logger: train_logger/valid_logger
    imgs: image tensor from data loader
    gt_det: ground-truth object-center maps
    det: predicted object-center heatmaps
    global_step: iteration
    """
    logger.add_images('image', imgs[:16], global_step)
    logger.add_images('label', gt_det[:16], global_step)
    logger.add_images('pred', torch.sigmoid(det[:16]), global_step)

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument('--log_dir')
    # Put custom arguments here
    parser.add_argument('-c', '--continue_training', action='store_true')

    args = parser.parse_args()
    train(args)
