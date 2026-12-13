from torchvision.models.detection import (RetinaNet_ResNet50_FPN_V2_Weights,
                                            retinanet_resnet50_fpn_v2)


modelweights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT 

model = retinanet_resnet50_fpn_v2(weights=modelweights)  

transforms = modelweights.transforms() 


def score_indexedset(exemplar, model, preproc, simfct, indexset, ds, device, *):
    pass