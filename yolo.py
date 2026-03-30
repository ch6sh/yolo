import torch
import torch.nn as nn
import warnings
from torchvision import transforms
from PIL import Image

print(torch.cuda.is_available())

class ConvBNSiLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ConvBNSiLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.silu(self.bn(self.conv(x)))
    
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut= True, e = 0.5):
        super(Bottleneck, self).__init__()
        c_ = int(out_channels * e)
        self.cv1 = ConvBNSiLU(in_channels, c_, 1, 1, 0)
        self.cv2 = ConvBNSiLU(c_, out_channels, 3, 1, 1)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

    
class C3(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks, stride = 1):
        super(C3, self).__init__()
        c_ = int(out_channels * 0.5)
        self.conv1 = ConvBNSiLU(in_channels, c_, kernel_size = 1)
        self.blocks = nn.Sequential(*[Bottleneck(c_, c_) for _ in range(num_blocks)])
        self.conv2 = ConvBNSiLU(in_channels, c_, kernel_size = 1)
        self.conv3 = ConvBNSiLU(out_channels, out_channels, kernel_size = 1)

    def forward(self, x):
     
        return self.conv3(torch.cat((self.conv2(x), self.blocks(self.conv1(x))), 1))

class SPPF(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size = 5):
        super(SPPF, self).__init__()
        c_ = in_channels // 2
        self.cv1 = ConvBNSiLU(in_channels, c_, 1, 1)
        self.cv2 = ConvBNSiLU(c_*4, out_channels, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride = 1, padding= kernel_size//2)

    def forward(self, x):
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y1 = self.m(x)
            y2 = self.m(y1)
            y3 = self.m(y2)
            return self.cv2(torch.cat((x, y1, y2, y3), 1))


class YoloModel(nn.Module):
    def __init__(self):
        super(YoloModel, self).__init__()

        # Backbone
        self.conv11 = ConvBNSiLU(3, 64,kernel_size=5, stride=2, padding=2)              # 320*320*64
        self.conv12 = ConvBNSiLU(64, 128, kernel_size =3, stride =2, padding=1)         # 160*160*128
        
        self.c311 = C3(128, 128, 3)
        self.conv13 = ConvBNSiLU(128, 256, kernel_size=3, stride = 2, padding = 1)      #80*80*256

        self.c312 = C3(256, 256, 6)
        self.conv14 = ConvBNSiLU(256, 512, kernel_size = 3, stride = 2, padding = 1)    #40*40*512

        self.c313 = C3(512, 512, 9)
        self.conv15 = ConvBNSiLU(512, 1024, kernel_size = 3, stride = 2, padding = 1)   #20*20*1024

        self.c314 = C3(1024, 1024, 3)
        self.sppf = SPPF(1024, 1024)


        # Neck
        self.conv21 = ConvBNSiLU(1024, 512, kernel_size = 1)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.c321 = C3(1024,512,3)
        self.conv22 = ConvBNSiLU(512, 256, kernel_size = 1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")

        self.c322 = C3(512, 256, 3)             # 80 * 80 * 256

        # Head
        self.conv2d31 = nn.Conv2d(256, 255, kernel_size = 1, stride = 1, padding = 0)

        self.conv31 = ConvBNSiLU(256, 256, kernel_size = 3, stride = 2, padding = 1) # 40 * 40 * 256
        self.c331 = C3(512, 512, 3)
        self.conv2d32 = nn.Conv2d(512, 255, kernel_size = 1, stride = 1, padding = 0)

        
        self.conv32 = ConvBNSiLU(512, 512, kernel_size= 3, stride = 2, padding = 1) # 20 * 20 * 256
        self.c332 = C3(1024, 1024, 3)
        self.conv2d33 = nn.Conv2d(1024, 255, kernel_size = 1, stride = 1, padding = 0)


    def forward(self, x):
       
        y1 = self.c312(self.conv13(self.c311(self.conv12(self.conv11(x)))))
        y2 = self.c313(self.conv14(y1))
        y3 = self.sppf(self.c314(self.conv15(y2)))

        z1 = self.conv21(y3)
        z2 = self.conv22(self.c321(torch.cat((y2, self.upsample1(z1)), 1)))
        z3 = self.c322(torch.cat((y1, self.upsample2(z2)), 1))

        p3 = self.conv2d31(z3)
        w1 = self.c331(torch.cat((z2, self.conv31(z3)), 1))
        p4 = self.conv2d32(w1)
        w2 = self.c332(torch.cat((z1, self.conv32(w1)), 1))
        p5 = self.conv2d33(w2)


        return (p3, p4, p5)




def chop_image(image, image_size):

    w, h = image.size
    scale = img_size / max(w, h)
    new_w, new_h = int(w*scale), int(h*scale)

    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    new_image = Image.new('RGB', (img_size, img_size), (0, 0, 0))
    new_image.paste(image, ((img_size-new_w)//2, (img_size- new_h)//2))
    return new_image
                    


if __name__ == "__main__":
    img_path = "E:\\project\\python\\oculus\\bus.jpg"
    img_size = 640

    image = Image.open(img_path)
    processed_image = chop_image(image, img_size)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    

    tensor_image = transform(processed_image)
    x = tensor_image.unsqueeze(0)

    yolo = YoloModel()
    output = yolo(x)
    print(output[0].shape)

