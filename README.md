# defect_detection_unet_pytorch
使用pytorch搭建unet网络进行气泡、毛刺缺陷的识别
v1.0_unet：
	完成 pytorch 版本的 unet 网络搭建与调试。
	改变 DEFECT_TYPE 即可切换训练类型。
	由于训练停止是根据loss的变化,且学习率固定,不同验证集的检出率/误检率/准确率差异很大
