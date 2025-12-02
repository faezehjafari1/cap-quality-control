#yolo.py

# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""
YOLO-specific modules.

Usage:
    $ python models/yolo.py --cfg yolov5s.yaml
"""

import argparse
import contextlib
import math
import os
import platform
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

import torch
import torch.nn as nn
import torch.nn.functional as F


FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
if platform.system() != "Windows":
    ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative
import json
from models.common import (
    C3,
    C3SPP,
    C3TR,
    SPP,
    SPPF,
    Bottleneck,
    BottleneckCSP,
    C3Ghost,
    C3x,
    Classify,
    Concat,
    Contract,
    Conv,
    CrossConv,
    DetectMultiBackend,
    DWConv,
    DWConvTranspose2d,
    Expand,
    Focus,
    GhostBottleneck,
    GhostConv,
    Proto,
    Stem,
    FusedMBConv,
    MBConv,
    ChannelAttention,
    SpatialAttention,
    CBAM,

)
from models.experimental import MixConv2d
from utils.autoanchor import check_anchor_order
from utils.general import LOGGER, check_version, check_yaml, colorstr, make_divisible, print_args
from utils.plots import feature_visualization
from utils.torch_utils import (
    fuse_conv_and_bn,
    initialize_weights,
    model_info,
    profile,
    scale_img,
    select_device,
    time_sync,
)

try:
    import thop  # for FLOPs computation
except ImportError:
    thop = None


class Detect1(nn.Module):
    # YOLOv5 Detect head for detection models
    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True, confidenceOutput=False):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)
        self.confidenceOutput = confidenceOutput

    def forward(self, x):

        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        c = []  # confidence output

        for i in range(self.nl):
            # print(f"Stride: {self.stride}")
            # print(f"Anchors: {self.anchors}")
            # print(f"na: {self.na}")
            # print(f"Index i: {i}")

            x[i] = self.m[i](x[i])  # conv
            # print(f"x[i] shape before view: {x[i].shape}")

            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            # print(f"x[i] shape after view: {x[i].shape}")

            if not self.training  and not self.confidenceOutput:  # inference
                if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                    xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                    xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf), 4)
                z.append(y.view(bs, self.na * nx * ny, self.no))
                c.append(torch.max(conf).item())

            elif self.confidenceOutput:
                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                c.append(torch.max(conf).item())

        #if not self.training or self.confidenceOutput:
        if self.confidenceOutput:
            # print('****** max-confidence ******', c)
            return c
        else:

            return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=check_version(torch.__version__, "1.10.0")):
        """Generates a mesh grid for anchor boxes with optional compatibility for torch versions < 1.10."""
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing="ij") if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5  # add grid offset, i.e. y = 2.0 * x - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid

class Detect_org(nn.Module):
    # YOLOv5 Detect head for detection models
    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True, confidenceOutput=False):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)
        self.confidenceOutput = confidenceOutput

    def forward(self, x):

        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        c = []  # confidence output

        for i in range(self.nl):
            # print(f"Stride: {self.stride}")
            # print(f"Anchors: {self.anchors}")
            # print(f"na: {self.na}")
            # print(f"Index i: {i}")

            x[i] = self.m[i](x[i])  # conv
            # print(f"x[i] shape before view: {x[i].shape}")

            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            # print(f"x[i] shape after view: {x[i].shape}")

            if not self.training  and not self.confidenceOutput:  # inference
                if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                    xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                    xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf), 4)
                z.append(y.view(bs, self.na * nx * ny, self.no))
                c.append(torch.max(conf).item())

            elif self.confidenceOutput:
                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                c.append(torch.max(conf).item())

        #if not self.training or self.confidenceOutput:
        if self.confidenceOutput:
            # print('****** max-confidence ******', c)
            return c
        else:

            return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=check_version(torch.__version__, "1.10.0")):
        """Generates a mesh grid for anchor boxes with optional compatibility for torch versions < 1.10."""
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing="ij") if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5  # add grid offset, i.e. y = 2.0 * x - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid


class Detect1(nn.Module):
    # YOLOv5 Detect head for detection models
    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True, confidenceOutput=False, return_features=False):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)
        self.confidenceOutput = False
        self.return_features = True  # whether to return feature maps for attention
        # confidenceOutput = False
        # return_features = True
    def forward(self, x):
        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        c = []  # confidence output
        features = []  # feature maps for attention

        for i in range(self.nl):
            # Apply conv layer
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)

            # Save feature maps before reshaping (for attention)
            features.append(x[i])

            # Reshape for detection output
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        if self.return_features:
            # Return feature maps for attention (before reshaping)
            return features

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=check_version(torch.__version__, "1.10.0")):
        """Generates a mesh grid for anchor boxes with optional compatibility for torch versions < 1.10."""
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing="ij") if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape) - 0.5  # add grid offset, i.e. y = 2.0 * x - 0.5
        anchor_grid = (self.anchors[i] * self.stride[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid

class Detect(nn.Module):
    # YOLOv5 Detect head for detection models
    stride = None  # strides computed during build
    dynamic = False  # force grid reconstruction
    export = False  # export mode

    def __init__(self, nc=80, anchors=(), ch=(), inplace=True, confidenceOutput=False, return_features=False):
        """Initializes YOLOv5 detection layer with specified classes, anchors, channels, and inplace operations."""
        super().__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        self.register_buffer("anchors", torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.inplace = inplace  # use inplace ops (e.g. slice assignment)
        self.confidenceOutput = False
        self.return_features = True  # whether to return feature maps for attention

    def forward(self, x):
        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        c = []  # confidence output
        features = []  # feature maps for attention

        # print(f"\n{'='*50}")
        # print("Detect Layer Input:")
        # if isinstance(x, list):
        #     for i, inp in enumerate(x):
        #         print(f"Input {i}: shape={inp.shape}, type={inp.dtype}")
        # else:
        #     print(f"Input: shape={x.shape}, type={x.dtype}")
        # print('='*50)

        for i in range(self.nl):
            # Apply conv layer
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)

            # Save feature maps before reshaping (for attention)
            features.append(x[i])
            # print(f"\nAfter conv {i}:")
            # print(f"Feature shape: {x[i].shape}, type={x[i].dtype}")

            # Reshape for detection output
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            # print(f"After reshape {i}:")
            # print(f"Output shape: {x[i].shape}, type={x[i].dtype}")

        # if self.return_features:
            # print("\nFinal returned features:")
            # for i, feat in enumerate(features):
                # print(f"Feature {i}: shape={feat.shape}, type={feat.dtype}")
            # print('='*50)
        return features

class Segment(Detect):
    # YOLOv5 Segment head for segmentation models
    def __init__(self, nc=80, anchors=(), nm=32, npr=256, ch=(), inplace=True):
        """Initializes YOLOv5 Segment head with options for mask count, protos, and channel adjustments."""
        super().__init__(nc, anchors, ch, inplace)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        self.no = 5 + nc + self.nm  # number of outputs per anchor
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)  # output conv
        self.proto = Proto(ch[0], self.npr, self.nm)  # protos
        self.detect = Detect.forward

    def forward(self, x):
        """Processes input through the network, returning detections and prototypes; adjusts output based on
        training/export mode.
        """
        p = self.proto(x[0])
        x = self.detect(self, x)
        return (x, p) if self.training else (x[0], p) if self.export else (x[0], p, x[1])

class BaseModel(nn.Module):
    """YOLOv5 base model."""

    def forward(self, x, profile=False, visualize=False):
        """Executes a single-scale inference or training pass on the YOLOv5 base model, with options for profiling and
        visualization.
        """
        return self._forward_once(x, profile, visualize)  # single-scale inference, train

    def _forward_once(self, x, profile=False, visualize=False):

        y, dt = [], []
        for i, m in enumerate(self.model):
            if hasattr(m, 'f') and m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]

            if profile:
                self._profile_one_layer(m, x, dt)

            x = m(x)
            y.append(x if i in self.save else None)

            if visualize:
                feature_visualization(x, m.type, i, save_dir=visualize)

        for i1, m1 in enumerate(self.model2, start=len(self.model)):
            if hasattr(m1, 'f') and m1.f != -1:
                x = y[m1.f] if isinstance(m1.f, int) else [x if j == -1 else y[j] for j in m1.f]
            if profile:
                self._profile_one_layer(m1, x, dt)

            x = m1(x)
            y.append(x if i1 in self.save else None)

            if visualize:
                feature_visualization(x, m1.type, i1, save_dir=visualize)

        return x

    def _profile_one_layer(self, m, x, dt):
        """Profiles a single layer's performance by computing GFLOPs, execution time, and parameters."""
        c = m == self.model2[-1]  # is final layer, copy input as inplace fix
        o = thop.profile(m, inputs=(x.copy() if c else x,), verbose=False)[0] / 1e9 * 2 if thop else 0  # FLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model2[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {o:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self):
        """Fuses Conv2d() and BatchNorm2d() layers in the model to improve inference speed."""
        LOGGER.info("Fusing layers... ")
        for m in self.model2.modules():
            if isinstance(m, (Conv, DWConv)) and hasattr(m, "bn"):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                delattr(m, "bn")  # remove batchnorm
                m.forward = m.forward_fuse  # update forward
        self.info()
        return self

    def info(self, verbose=False, img_size=640):
        """Prints model information given verbosity and image size, e.g., `info(verbose=True, img_size=640)`."""
        model_info(self, verbose, img_size)

    def _apply(self, fn):
        """Applies transformations like to(), cpu(), cuda(), half() to model tensors excluding parameters or registered
        buffers.
        """
        self = super()._apply(fn)
        m = self.model2[-1]  # Detect()
        if isinstance(m, (Detect, Segment)):
            m.stride = fn(m.stride)
            m.grid = list(map(fn, m.grid))
            if isinstance(m.anchor_grid, list):
                m.anchor_grid = list(map(fn, m.anchor_grid))
        return self

class DetectionModel(BaseModel):
    # YOLOv5 detection model
    def __init__(self, cfg="yolov5s.yaml", ch=3, nc=None, anchors=None):
        """Initializes YOLOv5 model with configuration file, input channels, number of classes, and custom anchors."""
        super().__init__()
        if isinstance(cfg, dict):
            self.yaml = cfg  # model dict
        else:  # is *.yaml
            import yaml  # for torch hub

            self.yaml_file = Path(cfg).name
            with open(cfg, encoding="ascii", errors="ignore") as f:
                self.yaml = yaml.safe_load(f)  # model dict

        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override yaml value
        if anchors:
            LOGGER.info(f"Overriding model.yaml anchors with anchors={anchors}")
            self.yaml["anchors"] = round(anchors)  # override yaml value
        self.model2, self.save = parse_model(deepcopy(self.yaml), ch=[ch])  # model, savelist
        self.names = [str(i) for i in range(self.yaml["nc"])]  # default names
        self.inplace = self.yaml.get("inplace", True)

        # Build strides, anchors
        m = self.model2[-1]  # Detect()
        if isinstance(m, (Detect, Segment)):
            def _forward(x):
                """Passes the input 'x' through the model and returns the processed output."""
                return self.forward(x)[0] if isinstance(m, Segment) else self.forward(x)

            s = 256  # 2x min stride
            m.inplace = self.inplace
            m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])  # forward
            check_anchor_order(m)
            m.anchors /= m.stride.view(-1, 1, 1)
            self.stride = m.stride
            self._initialize_biases()  # only run once

        # Init weights, biases
        initialize_weights(self)
        self.info()
        LOGGER.info("")

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Performs single-scale or augmented inference and may include profiling or visualization."""
        if augment:
            return self._forward_augment(x)  # augmented inference, None
        return self._forward_once(x, profile, visualize)  # single-scale inference, train

    def _forward_augment(self, x):
        """Performs augmented inference across different scales and flips, returning combined detections."""
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = self._forward_once(xi)[0]  # forward
            # cv2.imwrite(f'img_{si}.jpg', 255 * xi[0].cpu().numpy().transpose((1, 2, 0))[:, :, ::-1])  # save
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, 1), None  # augmented inference, train

    def _descale_pred(self, p, flips, scale, img_size):
        """De-scales predictions from augmented inference, adjusting for flips and image size."""
        if self.inplace:
            p[..., :4] /= scale  # de-scale
            if flips == 2:
                p[..., 1] = img_size[0] - p[..., 1]  # de-flip ud
            elif flips == 3:
                p[..., 0] = img_size[1] - p[..., 0]  # de-flip lr
        else:
            x, y, wh = p[..., 0:1] / scale, p[..., 1:2] / scale, p[..., 2:4] / scale  # de-scale
            if flips == 2:
                y = img_size[0] - y  # de-flip ud
            elif flips == 3:
                x = img_size[1] - x  # de-flip lr
            p = torch.cat((x, y, wh, p[..., 4:]), -1)
        return p

    def _clip_augmented(self, y):
        """Clips augmented inference tails for YOLOv5 models, affecting first and last tensors based on grid points and
        layer counts.
        """
        nl = self.model2[-1].nl  # number of detection layers (P3-P5)
        g = sum(4 ** x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[1] // g) * sum(4 ** x for x in range(e))  # indices
        y[0] = y[0][:, :-i]  # large
        i = (y[-1].shape[1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][:, i:]  # small
        return y

    def _initialize_biases(self, cf=None):
        """
        Initializes biases for YOLOv5's Detect() module, optionally using class frequencies (cf).

        For details see https://arxiv.org/abs/1708.02002 section 3.3.
        """
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1.
        m = self.model2[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):  # from
            b = mi.bias.view(m.na, -1)  # conv.bias(255) to (3,85)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            b.data[:, 5: 5 + m.nc] += (
                math.log(0.6 / (m.nc - 0.99999)) if cf is None else torch.log(cf / cf.sum())
            )  # cls
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

class SegmentationModel(DetectionModel):
    # YOLOv5 segmentation model
    def __init__(self, cfg="yolov5s-seg.yaml", ch=3, nc=None, anchors=None):
        """Initializes a YOLOv5 segmentation model with configurable params: cfg (str) for configuration, ch (int) for channels, nc (int) for num classes, anchors (list)."""
        super().__init__(cfg, ch, nc, anchors)

class ClassificationModel(BaseModel):
    # YOLOv5 classification model
    def __init__(self, cfg=None, model=None, nc=1000, cutoff=10):
        """Initializes YOLOv5 model with config file `cfg`, input channels `ch`, number of classes `nc`, and `cuttoff`
        index.
        """
        super().__init__()
        self._from_detection_model(model, nc, cutoff) if model is not None else self._from_yaml(cfg)

    def _from_detection_model(self, model, nc=1000, cutoff=10):
        """Creates a classification model from a YOLOv5 detection model, slicing at `cutoff` and adding a classification
        layer.
        """
        if isinstance(model, DetectMultiBackend):
            model = model.model  # unwrap DetectMultiBackend
        model.model = model.model[:cutoff]  # backbone
        m = model.model[-1]  # last layer
        ch = m.conv.in_channels if hasattr(m, "conv") else m.cv1.conv.in_channels  # ch into module
        c = Classify(ch, nc)  # Classify()
        c.i, c.f, c.type = m.i, m.f, "models.common.Classify"  # index, from, type
        model.model[-1] = c  # replace
        self.model2 = model.model
        self.stride = model.stride
        self.save = []
        self.nc = nc

    def _from_yaml(self, cfg):
        """Creates a YOLOv5 classification model from a specified *.yaml configuration file."""
        self.model2 = None

def parse_model(d, ch):
    """Parses a YOLOv5 model from a dict `d`, configuring layers based on input channels `ch` and model architecture."""
    LOGGER.info(f"\n{'':>3}{'from':>18}{'n':>3}{'params':>10}  {'module':<40}{'arguments':<30}")
    anchors, nc, gd, gw, act, ch_mul = (
        d["anchors"],
        d["nc"],
        d["depth_multiple"],
        d["width_multiple"],
        d.get("activation"),
        d.get("channel_multiple"),
    )
    if act:
        Conv.default_act = eval(act)  # redefine default activation, i.e. Conv.default_act = nn.SiLU()
        LOGGER.info(f"{colorstr('activation:')} {act}")  # print
    if not ch_mul:
        ch_mul = 8
    na = (len(anchors[0]) // 2) if isinstance(anchors, list) else anchors  # number of anchors
    no = na * (nc + 5)  # number of outputs = anchors * (classes + 5)

    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = eval(m) if isinstance(m, str) else m  # eval strings
        for j, a in enumerate(args):
            with contextlib.suppress(NameError):
                args[j] = eval(a) if isinstance(a, str) else a  # eval strings

        n = n_ = max(round(n * gd), 1) if n > 1 else n  # depth gain
        if m in {
            Conv,
            GhostConv,
            Bottleneck,
            GhostBottleneck,
            SPP,
            SPPF,
            DWConv,
            MixConv2d,
            Focus,
            CrossConv,
            BottleneckCSP,
            C3,
            C3TR,
            C3SPP,
            C3Ghost,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            Stem,
            FusedMBConv,
            MBConv
        }:
            c1, c2 = ch[f], args[0]
            if c2 != no:  # if not output
                c2 = make_divisible(c2 * gw, ch_mul)

            args = [c1, c2, *args[1:]]
            if m in {BottleneckCSP, C3, C3TR, C3Ghost, C3x}:
                args.insert(2, n)  # number of repeats
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        # TODO: channel, gw, gd
        elif m in {Detect, Segment}:
            args.append([ch[x] for x in f])
            if isinstance(args[1], int):  # number of anchors
                args[1] = [list(range(args[1] * 2))] * len(f)
            if m is Segment:
                args[3] = make_divisible(args[3] * gw, ch_mul)
        elif m is Contract:
            c2 = ch[f] * args[0] ** 2
        elif m is Expand:
            c2 = ch[f] // args[0] ** 2
        else:
            c2 = ch[f]

        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module
        t = str(m)[8:-2].replace("__main__.", "")  # module type
        np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type, m_.np = i, f, t, np  # attach index, 'from' index, type, number params
        LOGGER.info(f"{i:>3}{str(f):>18}{n_:>3}{np:10.0f}  {t:<40}{str(args):<30}")  # print
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)

########################################################################################################

class CustomConcat(nn.Module):
    def __init__(self, dim=1):
        super(CustomConcat, self).__init__()
        self.dim = dim

    def forward(self, inputs):
        # print('************************************************++++++++++++++*************************************************')

        scale_factors = inputs[0]
        # scale_factors = [1, 1, 1]

        # print('scale_factors', scale_factors)

        x30 = inputs[1] * scale_factors[0]
        x31 = inputs[2] * scale_factors[1]
        x33 = inputs[3] * scale_factors[2]

        # print(f"x30 shape: {x30.shape}")
        # print(f"x31 shape: {x31.shape}")
        # print(f"x33 shape: {x33.shape}")

        return torch.cat([x30, x31, x33], dim=self.dim)

# class CustomPool1(nn.Module):
#     def __init__(self, dim=1):
#         super(CustomPool, self).__init__()
#         self.dim = dim
#
#     def forward(self, inputs):
#         # print('************************************************++++++++++++++*************************************************')
#
#         # scale_factors = inputs[0]
#         f1= inputs[0]
#         f2= inputs[1]
#         f3= inputs[2]
#         print('***1***', f1.shape)
#         print('***2***', f2.shape)
#         print('***3***', f3.shape)
#         # x30 = inputs[1] * scale_factors[0]
#         # x31 = inputs[2] * scale_factors[1]
#         # x33 = inputs[3] * scale_factors[2]
#         #
#         # x30 = inputs[1] * 1
#         # x31 = inputs[2] * 1
#         # x33 = inputs[3] * 1
#
#         # Stack tensors along a new dimension for channels (dim=1 -> channel)
#         # stacked_tensors = torch.stack([x30, x31, x33], dim=self.dim)  # Shape: [11, 3, 16, 20, 20]
#
#         # Apply max pooling over the new channel dimension (dim=1, the stacked tensors)
#         # avg_tensor = torch.mean(stacked_tensors, dim=self.dim)  # Shape: [11, 16, 20, 20]
#         # max_tensor, _ = torch.max(stacked_tensors, dim=self.dim)  # Shape: [11, 16, 20, 20]
#
#         return inputs

class CustomPool2(nn.Module):
    # def __init__(self):
    #     super().__init__()
    def __init__(self, dim=1):
        super(CustomPool, self).__init__()
        self.dim = dim

        self.se_attention0 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(18, 18 // 16, 1),
            nn.ReLU(),
            nn.Conv2d(18 // 16, 18, 1),
            nn.Sigmoid()
        )
        self.se_attention1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(18, 18 // 16, 1),
            nn.ReLU(),
            nn.Conv2d(18 // 16, 18, 1),
            nn.Sigmoid()
        )
        self.se_attention2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(18, 18 // 16, 1),
            nn.ReLU(),
            nn.Conv2d(18 // 16, 18, 1),
            nn.Sigmoid()
        )

        # Downsample برای تبدیل به 10×10
        self.downsample40_to10 = nn.Sequential(
            nn.Upsample(scale_factor=0.25, mode='nearest'),
            nn.Conv2d(18, 18, 3, padding=1)  # برای حفظ اطلاعات
        )
        self.downsample20_to10 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='nearest'),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        # اعمال SE Attention قبل از تغییر مقیاس
        f0 = self.se_attention0(f0)
        f1 = self.se_attention1(f1)
        f2 = self.se_attention2(f2)

        print('***11***', f0.shape)
        print('***22***', f1.shape)
        print('***33***', f2.shape)


        # تغییر مقیاس به 10×10
        f0_10 = self.downsample40_to10(f0)
        f1_10 = self.downsample20_to10(f1)
        f2_10 = f2  # بدون تغییر

        print('***1***', f0_10.shape)
        print('***2***', f1_10.shape)
        print('***3***', f2_10.shape)

        # کانکت ویژگی‌ها
        combined = torch.cat([f0_10, f1_10, f2_10], dim=1)
        return combined
import torch.nn.functional as F

class CustomConv1x1_org(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CustomConv1x1, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, inputs):
        scale_factors = inputs[0]

        x30 = inputs[1] * scale_factors[0]
        x31 = inputs[2] * scale_factors[1]
        x33 = inputs[3] * scale_factors[2]

        x = torch.cat([x30, x31, x33], dim=1)  # [B, C*3, H, W]
        out = self.conv(x)  # [B, out_channels, H, W]
        return out

class Custom_se(nn.Module):   #se + pooling
    def __init__(self, dim=1):
        super(Custom_se, self).__init__()
        self.dim = dim

        # تعریف SE Attention
        def make_se(channels):
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels // 16, 1),
                nn.ReLU(),
                nn.Conv2d(channels // 16, channels, 1),
                nn.Sigmoid()
            )

        self.se_attention0 = make_se(18)
        self.se_attention1 = make_se(18)
        self.se_attention2 = make_se(18)


        self.resize = nn.AdaptiveAvgPool2d(None)

    def forward(self, features):
        f0, f1, f2 = features

        # اعمال SE Attention
        f0 = f0 * self.se_attention0(f0)
        f1 = f1 * self.se_attention1(f1)
        f2 = f2 * self.se_attention2(f2)

        target_size = f2.shape[2:]

        f0_resized = F.adaptive_avg_pool2d(f0, target_size)
        f1_resized = F.adaptive_avg_pool2d(f1, target_size)

        # stacked_tensors = torch.stack([f0_resized, f1_resized, f2], dim=self.dim)  # Shape: [11, 3, 16, 20, 20]
        # print('***stacked_tensors***:', stacked_tensors.shape)

        combined = torch.cat([f0_resized, f1_resized, f2], dim=self.dim)
        print('**combined**:', combined.shape)

        return combined

class ScaleAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # لایه‌های مشترک برای محاسبه توجه مقیاسی
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # محاسبه query, key, value
        b, c, h, w = x.size()
        query = self.query(x).view(b, -1, h * w).permute(0, 2, 1)  # [B, N, C']
        key = self.key(x).view(b, -1, h * w)  # [B, C', N]
        value = self.value(x).view(b, -1, h * w)  # [B, C, N]

        # محاسبه ماتریس توجه
        attention = torch.bmm(query, key)  # [B, N, N]
        attention = F.softmax(attention, dim=-1)

        # اعمال توجه
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(b, c, h, w)

        return self.gamma * out + x  # Residual connection


class CustomConv1x1(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CustomConv1x1, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        se_channels = 54
        cbam_channels = 48
        reduction_ratio = 2

        self.se_reduce = nn.Conv2d(se_channels, se_channels // reduction_ratio, kernel_size=1)
        self.cbam_reduce = nn.Conv2d(cbam_channels, cbam_channels // reduction_ratio, kernel_size=1)


        self.attention = nn.Sequential(
            nn.Conv2d((se_channels + cbam_channels) // reduction_ratio, 1, kernel_size=1), nn.Sigmoid())

        self.final_conv = nn.Conv2d(se_channels + cbam_channels, cbam_channels, kernel_size=1)

    def forward(self, inputs):
        se = inputs[0]
        se_red = self.se_reduce(se)  # [4, 13, 10, 10]


        x30 = inputs[1]
        x31 = inputs[2]
        x33 = inputs[3]

        cbam = torch.cat([x30, x31, x33], dim=1)  # [B, C*3, H, W]
        cbam_red = self.cbam_reduce(cbam)

        attention = self.attention(torch.cat([se_red, cbam_red], dim=1))  # [4, 1, 10, 10]

        fused = torch.cat([se * attention, cbam * (1 - attention)], dim=1)
        x = self.final_conv(fused)

        return x

class IdentityLayer(nn.Module):
    def __init__(self):
        super(IdentityLayer, self).__init__()

    def forward(self, x):

        return x

class DoubleChannels(nn.Module):
    def __init__(self):
        super(DoubleChannels, self).__init__()

    def forward(self, x):
        return torch.cat([x, x], dim=1)

class DualAttentionFusionjam(nn.Module):
    def __init__(self, channels_cbam, channels_scale, reduction_ratio=4):
        super().__init__()

        self.adjust_cbam = nn.Conv2d(48, 54, kernel_size=1)

        self.adjust_scale = nn.Conv2d(54, 48, kernel_size=1)

        self.conv = nn.Conv2d(48, 48, kernel_size=1)

    def forward(self, inputs):
        scale_features = inputs[0]  # [B, 54, H, W]

        x30, x31, x33 = inputs[1], inputs[2], inputs[3]

        cbam_features = torch.cat([x30, x31, x33], dim=1)  # [B, 48, H, W]


        # cbam_features = self.adjust_cbam(cbam_features)  # [B, 54, H, W]

        scale_features = self.adjust_scale(scale_features)  # [B, 48, H, W]

        output = cbam_features + scale_features

        out = self.conv(output)  # [B, out_channels, H, W]
        return out

class CustomPool_scale12_33(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=0.25, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)

        f0_resized = self.upsample_f0(f0)
        f1_resized = self.upsample_f1(f1)

        combined = torch.cat([f0_resized, f1_resized, f2], dim=self.dim)
        print('Combined output shape:', combined.shape)
        return combined

class CustomPool_scale0(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)

        # تغییر همه به مقیاس 4×4
        f0_resized = nn.functional.interpolate(f0, scale_factor=0.25, mode='bilinear',
                                               align_corners=False)  # 16×16 → 4×4
        f1_resized = nn.functional.interpolate(f1, scale_factor=0.5, mode='bilinear', align_corners=False)  # 8×8 → 4×4

        combined = torch.cat([f0_resized, f1_resized, f2], dim=self.dim)  # همه 4×4
        print('Combined output shape:', combined.shape)
        return combined


class DualAttentionFusion12_3(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        # مرحله اول: تطبیق ابعاد
        self.scale_adjust = nn.Conv2d(channels_scale, channels_cbam, 1)

        # توجه مکانی
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # توجه کانالی
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        # لایه نهایی
        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)

        # ترکیب اولیه
        combined = torch.cat([cbam_features, scale_features], dim=1)

        # توجه مکانی
        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))

        # توجه کانالی
        channel_att = self.channel_att(combined)

        # اعمال توجه دوگانه
        attended = combined * spatial_att * channel_att
        # attended = combined
        # خروجی نهایی
        return self.final_conv(attended)


class DualAttentionFusion0(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************این نسخه از DualAttentionFusion در حال استفاده است (نسخه 2)")
        self.scale_adjust = nn.Sequential(
            nn.Conv2d(channels_scale, channels_cbam, 1),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)  # اضافه کردن این خط
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])  # [1, 54, 4, 4] -> [1, 48, 16, 16]
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)  # [1, 48, 16, 16]

        combined = torch.cat([cbam_features, scale_features], dim=1)  # [1, 96, 16, 16]

        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)

        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(combined)

        attended = combined * spatial_att * channel_att

        return self.final_conv(attended)

class CustomPool_scale13_2(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)


        f0_resized = nn.functional.interpolate(f0, scale_factor=0.5, mode='bilinear',
                                               align_corners=False)  # 16×16 → 8×8
        f2_resized = nn.functional.interpolate(f2, scale_factor=2, mode='bilinear', align_corners=False)  # 8×8 → 4×4

        combined = torch.cat([f0_resized,f1, f2_resized], dim=self.dim)  # همه 4×4
        print('Combined output shape:', combined.shape)
        return combined


class DualAttentionFusion13_2(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************این نسخه از DualAttentionFusion در حال استفاده است (نسخه 2)")
        self.scale_adjust = nn.Conv2d(channels_scale, channels_cbam, 1)  # حذف Upsample

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])  # [1, 54, 8, 8] -> [1, 48, 8, 8]
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)  # [1, 48, 8, 8]

        combined = torch.cat([cbam_features, scale_features], dim=1)  # [1, 96, 8, 8]


        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(combined)
        attended = combined * spatial_att * channel_att

        return self.final_conv(attended)



class CustomPool_scale13__2(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)


        f0_resized = nn.functional.interpolate(f0, scale_factor=0.5, mode='bilinear',
                                               align_corners=False)  # 16×16 → 8×8
        f2_resized = nn.functional.interpolate(f2, scale_factor=2, mode='bilinear', align_corners=False)  # 8×8 → 4×4

        combined = torch.cat([f0_resized,f1, f2_resized], dim=self.dim)  # همه 4×4
        print('Combined output shape:', combined.shape)
        return combined
class DualAttentionFusion13__2(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************این نسخه از DualAttentionFusion در حال استفاده است (نسخه 2)")
        self.scale_adjust = nn.Conv2d(channels_scale, channels_cbam, 1)  # حذف Upsample

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])  # [1, 54, 8, 8] -> [1, 48, 8, 8]
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)  # [1, 48, 8, 8]

        combined = torch.cat([cbam_features, scale_features], dim=1)  # [1, 96, 8, 8]

        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(combined)
        attended = combined * spatial_att * channel_att

        return self.final_conv(attended)



class CustomPool_scale23__1(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)

        # تغییر همه به مقیاس 4×4
        f0_resized = nn.functional.interpolate(f0, scale_factor=0.25, mode='bilinear',
                                               align_corners=False)  # 16×16 → 4×4
        f1_resized = nn.functional.interpolate(f1, scale_factor=0.5, mode='bilinear', align_corners=False)  # 8×8 → 4×4

        combined = torch.cat([f0_resized, f1_resized, f2], dim=self.dim)  # همه 4×4
        print('Combined output shape:', combined.shape)
        return combined
class DualAttentionFusion23__1(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************این نسخه از DualAttentionFusion در حال استفاده است (نسخه 2)")
        self.scale_adjust = nn.Sequential(
            nn.Conv2d(channels_scale, channels_cbam, 1),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)  # اضافه کردن این خط
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])  # [1, 54, 4, 4] -> [1, 48, 16, 16]
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)  # [1, 48, 16, 16]

        combined = torch.cat([cbam_features, scale_features], dim=1)  # [1, 96, 16, 16]

        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)

        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(combined)

        attended = combined * spatial_att * channel_att

        return self.final_conv(attended)



class CustomPool_scale12_3(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.scale_attention0 = ScaleAttention(18)
        self.scale_attention1 = ScaleAttention(18)
        self.scale_attention2 = ScaleAttention(18)

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=0.25, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features

        f0 = self.scale_attention0(f0)
        f1 = self.scale_attention1(f1)
        f2 = self.scale_attention2(f2)

        f0_resized = self.upsample_f0(f0)
        f1_resized = self.upsample_f1(f1)

        combined = torch.cat([f0_resized, f1_resized, f2], dim=self.dim)
        print('Combined output shape:', combined.shape)
        return combined
class DualAttentionFusion12_3(nn.Module):
    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************این نسخه از DualAttentionFusion در حال استفاده است (نسخه 2)")
        self.scale_adjust = nn.Conv2d(channels_scale, channels_cbam, 1)


        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam * 2, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam * 2, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam * 2, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )

    def forward(self, inputs):
        scale_features = self.scale_adjust(inputs[0])
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)
        combined = torch.cat([cbam_features, scale_features], dim=1)

        avg_out = torch.mean(combined, dim=1, keepdim=True)
        max_out, _ = torch.max(combined, dim=1, keepdim=True)

        spatiyal_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(combined)

        attended = combined * spatiyal_att * channel_att
        # attended = combined * 1

        return self.final_conv(attended)



class CustomPool_scale_Disabled(nn.Module):
    """نسخه غیرفعال شده CustomPool_scale بدون ScaleAttention"""

    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

        self.upsample_f0 = nn.Sequential(
            nn.Upsample(scale_factor=0.25, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )
        self.upsample_f1 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
            nn.Conv2d(18, 18, 3, padding=1)
        )

    def forward(self, features):
        f0, f1, f2 = features
        f0_resized = self.upsample_f0(f0)
        f1_resized = self.upsample_f1(f1)
        return torch.cat([f0_resized, f1_resized, f2], dim=self.dim)

class DualAttentionFusion_NoScale(nn.Module):
    """نسخه بدون Scale از DualAttentionFusion"""

    def __init__(self, channels_cbam=48, channels_scale=54):
        super().__init__()
        print("*******************حالت بدون Scale فعال است")

        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels_cbam, channels_cbam // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels_cbam // 8, channels_cbam, 1),
            nn.Sigmoid()
        )

        self.final_conv = nn.Sequential(
            nn.Conv2d(channels_cbam, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

    def forward(self, inputs):
        cbam_features = torch.cat([inputs[1], inputs[2], inputs[3]], dim=1)
        avg_out = torch.mean(cbam_features, dim=1, keepdim=True)
        max_out, _ = torch.max(cbam_features, dim=1, keepdim=True)
        spatial_att = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        channel_att = self.channel_att(cbam_features)
        attended = cbam_features * spatial_att * channel_att
        return self.final_conv(attended)


class DetectionModel3(BaseModel):
    # YOLOv5 detection model
    def __init__(self, cfg="", ch=3, nc=None, anchors=None , YoloOnly = True):
        """Initializes YOLOv5 model with configuration file, input channels, number of classes, and custom anchors."""
        super().__init__()
        # ancher
        if anchors is None:
            anchors = [[10, 13, 16, 30, 33, 23]
                , [30, 61, 62, 45, 59, 119]
                , [116, 90, 156, 198, 373, 326]]

        self.yolo_only = YoloOnly

        # Define Model
        concat1 = Concat(1)
        concat2 = Concat(1)
        concat3 = Concat(1)
        concat4 = Concat(1)
        detect = Detect(nc,  anchors, [16, 32, 64], confidenceOutput = not YoloOnly)



        # cbam1 = IdentityLayer()
        # cbam2 = IdentityLayer()
        # cbam3 = IdentityLayer()

        cbam1 = CBAM(8, 8)
        cbam2 = CBAM(16, 16)
        cbam3 = CBAM(16, 16)


        #concat_custom1 = CustomPool_scale_Disabled(dim=1)  ##********************* delet scale
        #concat_custom = DualAttentionFusion_NoScale(48, 54)##**#******************* delet scale

        concat_custom1 = CustomPool_scale12_3(dim=1)
        # # # concat_custom = CustomConv1x1(in_channels=16 * 3, out_channels=16)
        concat_custom = DualAttentionFusion12_3(48, 54)

        cbam1.f = 7
        cbam2.f = 9
        cbam3.f = 11

        concat1.f = [-1, 9]
        concat2.f = [-1, 7]
        concat3.f = [-1, 17]
        concat4.f = [-1, 13]

        detect.f = [20, 23, 26]

        concat_custom1.f = 27
        concat_custom.f = [28, 32, 35, 37]
        # concat_custom.f = [28, 31, 33, 37]

        id_layer1 = IdentityLayer()
        id_layer2 = IdentityLayer()
        id_layer3 = IdentityLayer()

        id_layer1.f = 7
        id_layer2.f = 9
        id_layer3.f = 11

        # Backbone layers
        self.model1 = nn.Sequential(
            Stem(ch, 8, 3, 2), #0
            FusedMBConv(8, 8, 3, 1, 1), #1
            FusedMBConv(8, 16, 3, 2, 4), #2
            FusedMBConv(16, 16, 3, 1, 4), #3
            FusedMBConv(16, 16, 3, 2, 4), #4
            FusedMBConv(16, 16, 3, 1, 4), #5
            MBConv(16, 8, 3, 2, 4), #6
            nn.Sequential( #7
                MBConv(8, 8, 3, 1, 4),
                MBConv(8, 8, 3, 1, 4)
            ),
            MBConv(8, 16, 3, 2, 6), #8
            nn.Sequential(  #9
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6)
            ),
            MBConv(16, 16, 3, 2, 4), #10
            nn.Sequential(  #11
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4)
            ),
            SPPF(16, 32, 5), #12
        )

        # Head layers moved to model2
        self.model2 = nn.Sequential(
            Conv(32, 32, 1, 1), #13
            nn.Upsample(None, 2, 'nearest'), #14
            concat1, #15
            C3(48, 16, 1, False), #16

            Conv(16, 16, 1, 1), #17
            nn.Upsample(None, 2, 'nearest'), #18
            concat2, #19
            C3(24, 16, 1, False), #20

            Conv(16, 16, 3, 2), #21
            concat3, #22
            C3(32, 32, 1, False), #23

            Conv(32, 32, 3, 2), #24
            concat4, #25
            C3(64, 64, 1, False), #26

            detect #27
        )

        # self.model3 = nn.Sequential(



        self.model3 = nn.Sequential(
            concat_custom1,
            cbam1,  # 28
            nn.Upsample(scale_factor=0.25, mode='nearest'),  # 29
            DoubleChannels(),  # 30
            nn.BatchNorm2d(16), #32

            cbam2,  # 32
            nn.Upsample(scale_factor=0.5, mode='nearest'),  # 33
            nn.BatchNorm2d(16),  # 35

            cbam3,  # 35
            nn.BatchNorm2d(16),  # 36

            concat_custom,  # 37
            nn.AdaptiveAvgPool2d(4),  # 38
            nn.Flatten(),  # 39

            # nn.Linear(16, 16),
            nn.Linear(1024, 4),
            # nn.Linear(864, 16),
            nn.Dropout(p=0.3),
            nn.LayerNorm(4),
            nn.ReLU(),
            # nn.Linear(64, 1),
            # nn.Sigmoid()  #
            nn.Linear(4, 2),
            nn.Softmax(dim=1)
        )



        self.save = [7, 9, 11, 13, 17, 20, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]
        self.names = [str(i) for i in range(nc)]
        self.inplace = True

        # Build strides, anchors
        m = self.model2[-1]
        if isinstance(m, (Detect, Segment)):
            def _forward(x):
                return self.forward(x)[0] if isinstance(m, Segment) else self.forward(x)

            s = 256
            m.inplace = self.inplace
            # m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])
            m.stride = torch.tensor([s / x.shape[-2] if x.dim() > 1 else 1 for x in _forward(torch.zeros(1, ch, s, s))])

            check_anchor_order(m)
            m.anchors /= m.stride.view(-1, 1, 1)
            self.stride = m.stride
            self._initialize_biases()

            # Init weights, biases
        initialize_weights(self)
        self.info()
        LOGGER.info("")

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Performs single-scale or augmented inference and may include profiling or visualization."""
        if augment:
            return self._forward_augment(x)
        return self._forward_once(x, profile, visualize)

    def _forward_once(self, x, profile=False, visualize=False):
        """Performs a forward pass on the model, enabling profiling and feature visualization options."""
        y, dt = [], []
        for i, m in enumerate(self.model1):

            if hasattr(m, 'f') and m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]

            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)

            if isinstance(x, list):
                print(f" after = Layer {i} in model1 ({m.__class__.__name__}) output is a list with shapes: {len(x)},  {type(x)}")
            elif isinstance(x, torch.Tensor):
                print(f" after = Layer {i} in model1 ({m.__class__.__name__}) output shape:", x.shape, type(x))


            y.append(x if i in self.save else None)

            if visualize:
                feature_visualization(x, m.type, i, save_dir=visualize)

        for i1, m1 in enumerate(self.model2, start=len(self.model1)):

            if hasattr(m1, 'f') and m1.f != -1:
                x = y[m1.f] if isinstance(m1.f, int) else [x if j == -1 else y[j] for j in m1.f]
            if profile:
                self._profile_one_layer(m1, x, dt)

            x = m1(x)

            if isinstance(x, list):
                print(f"after = Layer {i1} in model1 ({m1.__class__.__name__}) output is a list with shapes: {len(x)}, {type(x)}")
            elif isinstance(x, torch.Tensor):
                print(f"after = Layer {i1} in model1 ({m1.__class__.__name__}) output shape:", x.shape, type(x))

            y.append(x if i1 in self.save else None)

            if visualize:
                feature_visualization(x, m1.type, i1, save_dir=visualize)

        if not self.yolo_only:
            for i2, m2 in enumerate(self.model3, start=len(self.model1)+len(self.model2)):

                if hasattr(m2, 'f') and m2.f != -1:
                    x = y[m2.f] if isinstance(m2.f, int) else [x if j == -1 else y[j] for j in m2.f]
                if profile:
                    self._profile_one_layer(m2, x, dt)

                x = m2(x)

                if isinstance(m2, CBAM):  # فرض می‌کنیم کلاس CBAM را import کرده‌اید
                    print(f"CBAM layer {i2} output shape: {x.shape}")

                if isinstance(x, list):
                    print( f"after = Layer {i2} in model1 ({m2.__class__.__name__}) output is a list with shapes: {len(x)}, {type(x)}")
                elif isinstance(x, torch.Tensor):
                    print( f"after = Layer {i2} in model1 ({m2.__class__.__name__}) output shape:", x.shape, type(x))

                y.append(x if i2 in self.save else None)

                if visualize:
                    feature_visualization(x, m2.type, i2, save_dir=visualize)

        print(f"Final model output shape: {x.shape if isinstance(x, torch.Tensor) else [t.shape for t in x]}")

        return x

    def _forward_augment(self, x):
        """Performs augmented inference across different scales and flips, returning combined detections."""
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = self._forward_once(xi)[0]  # forward
            # cv2.imwrite(f'img_{si}.jpg', 255 * xi[0].cpu().numpy().transpose((1, 2, 0))[:, :, ::-1])  # save
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, 1), None  # augmented inference, train

    def _descale_pred(self, p, flips, scale, img_size):
        """De-scales predictions from augmented inference, adjusting for flips and image size."""
        if self.inplace:
            p[..., :4] /= scale  # de-scale
            if flips == 2:
                p[..., 1] = img_size[0] - p[..., 1]  # de-flip ud
            elif flips == 3:
                p[..., 0] = img_size[1] - p[..., 0]  # de-flip lr
        else:
            x, y, wh = p[..., 0:1] / scale, p[..., 1:2] / scale, p[..., 2:4] / scale  # de-scale
            if flips == 2:
                y = img_size[0] - y  # de-flip ud
            elif flips == 3:
                x = img_size[1] - x  # de-flip lr
            p = torch.cat((x, y, wh, p[..., 4:]), -1)
        return p

    def _clip_augmented(self, y):
        """Clips augmented inference tails for YOLOv5 models, affecting first and last tensors based on grid points and
        layer counts.
        """
        nl = self.model2[-1].nl  # number of detection layers (P3-P5)
        g = sum(4 ** x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[1] // g) * sum(4 ** x for x in range(e))  # indices
        y[0] = y[0][:, :-i]  # large
        i = (y[-1].shape[1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][:, i:]  # small
        return y

    def _initialize_biases(self, cf=None):
        """
        Initializes biases for YOLOv5's Detect() module, optionally using class frequencies (cf).

        For details see https://arxiv.org/abs/1708.02002 section 3.3.
        """
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1.
        m = self.model2[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):  # from
            b = mi.bias.view(m.na, -1)  # conv.bias(255) to (3,85)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            b.data[:, 5: 5 + m.nc] += (
                math.log(0.6 / (m.nc - 0.99999)) if cf is None else torch.log(cf / cf.sum())
            )  # cls
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

Model = DetectionModel3  # retain YOLOv5 'Model' class for backwards compatibility
# Model = DetectionModel2(cfg="", ch=1, nc=2, anchors=None)  # retain YOLOv5 'Model' class for backwards compatibility

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="yolov5s.yaml", help="model.yaml")
    parser.add_argument("--batch-size", type=int, default=1, help="total batch size for all GPUs")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--profile", action="store_true", help="profile model speed")
    parser.add_argument("--line-profile", action="store_true", help="profile model speed layer by layer")
    parser.add_argument("--test", action="store_true", help="test all yolo*.yaml")
    opt = parser.parse_args()
    opt.cfg = check_yaml(opt.cfg)  # check YAML
    print_args(vars(opt))
    device = select_device(opt.device)

    # Create model
    im = torch.rand(opt.batch_size, 3, 640, 640).to(device)
    model = Model(opt.cfg).to(device)

    # Options
    if opt.line_profile:  # profile layer by layer
        model(im, profile=True)

    elif opt.profile:  # profile forward-backward
        results = profile(input=im, ops=[model], n=3)

    elif opt.test:  # test all models
        for cfg in Path(ROOT / "models").rglob("yolo*.yaml"):
            try:
                _ = Model(cfg)
            except Exception as e:
                print(f"Error in {cfg}: {e}")

    else:  # report fused model summary
        model.fuse()


