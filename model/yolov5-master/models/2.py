class DetectionModel2(BaseModel):
    # YOLOv5 detection model

    def __init__(self, cfg="", ch=3, nc=None, anchors=None):
        """Initializes YOLOv5 model with configuration file, input channels, number of classes, and custom anchors."""
        super().__init__()

        # ancher
        if anchors is None:
            anchors = [[10, 13, 16, 30, 33, 23]
                , [30, 61, 62, 45, 59, 119]
                , [116, 90, 156, 198, 373, 326]]

        # Define Model
        concat1 = Concat(1)
        concat2 = Concat(1)
        concat3 = Concat(1)
        concat4 = Concat(1)
        detect = Detect(nc, anchors, [64, 128, 256])

        concat1.f = [-1, 9]
        concat2.f = [-1, 7]
        concat3.f = [-1, 17]
        concat4.f = [-1, 13]
        detect.f = [20, 23, 26]

        self.model = nn.Sequential(

            # backbone
            Stem(ch, 8, 3, 2),  # [0-stem] =>          in:3 out:8 kernel:3 stride:1
            FusedMBConv(8, 8, 3, 1, 1),  # [1-FusedMBConv] =>   in:8 out:8 kernel:3 stride:1 expansion: 1
            FusedMBConv(8, 16, 3, 2, 4),  # [2-FusedMBConv] =>   in:8 out:16 kernel:3 stride:2 expansion: 4
            FusedMBConv(16, 16, 3, 1, 4),  # [3-FusedMBConv] =>   in:16 out:16 kernel:3 stride:1 expansion: 4
            FusedMBConv(16, 16, 3, 2, 4),  # [4-FusedMBConv] =>   in:16 out:16 kernel:3 stride:2 expansion: 4
            FusedMBConv(16, 16, 3, 1, 4),  # [5-FusedMBConv] =>   in:16 out:16 kernel:3 stride:1 expansion: 4
            MBConv(16, 8, 3, 2, 4),  # [6-MBConv] =>        in:16 out:8 kernel:3 stride:2 expansion: 4
            nn.Sequential  # [7-MBConv]=>         in:8 out:8 kernel:3 stride:1 expansion: 4
                (
                MBConv(8, 8, 3, 1, 4),
                MBConv(8, 8, 3, 1, 4)
            ),
            MBConv(8, 16, 3, 2, 6),  # [8-MBConv]= >        in:8 out:16 kernel:3 stride:2 expansion: 6
            nn.Sequential  # [9-MBConv]= >        in:16 out:16 kernel:3 stride:1 expansion: 6
                (
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6)
            ),
            MBConv(16, 16, 3, 2, 4),  # [10-MBConv]= >       in:16 out:16 kernel:3 stride:2 expansion: 4
            nn.Sequential(  # [11-MBConv]= >       in:16 out:16 kernel:3 stride:1 expansion: 4
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4)
            ),
            SPPF(16, 256, 5),  # [12-SPPF]= >         in:16 out:256 kernel:5

            # head
            Conv(256, 128, 1, 1),  # [13-Conv]= >         in:256 out:128 kernel:1 stride:1
            nn.Upsample(None, 2, 'nearest'),  # [14-Upsample]= >     scale : 2
            concat1,  # [15-Concat]= >       dimension : 1  [9 + -1]
            C3(144, 128, 1, False),  # [16-C3]= >           in:144 out:128 Bottleneck count: 1, sumInput : False

            Conv(128, 64, 1, 1),  # [17-Conv]= >         in:128 out:64 kernel:1 stride:1
            nn.Upsample(None, 2, 'nearest'),  # [18-Upsample]= >     scale : 2
            concat2,  # [19-Concat]= >       dimension : 1 => [7 + -1]
            C3(72, 64, 1, False),  # [20-C3]= >           in:72 out:64 Bottleneck count: 1, sumInput : False

            Conv(64, 64, 3, 2),  # [21-Conv]= >         in:64 out:64 kernel:3 stride:2
            concat3,  # [22-Concat]= >       dimension : 1 => [17 + -1]
            C3(128, 128, 1, False),  # [23-C3]= >           in:128 out:128 Bottleneck count: 1, sumInput : False

            Conv(128, 128, 3, 2),  # [24-Conv]= >         in:128 out:128 kernel:3 stride:2
            concat4,  # [25-Concat]= >       dimension : 1 => [13 + -1]
            C3(256, 256, 1, False),  # [26-C3]= >           in:256 out:256 Bottleneck count: 1, sumInput : False

            detect  # [27-Detect]= >       [20, 23, 26]
        )

        self.save = [7, 9, 13, 17, 20, 23, 26]  # savelist
        self.names = [str(i) for i in range(nc)]
        self.inplace = True

        # Build strides, anchors
        m = self.model[-1]  # Detect()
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

    def _forward_once(self, x, profile=False, visualize=False):

        """Performs a forward pass on the YOLOv5 model, enabling profiling and feature visualization options."""
        y, dt = [], []  # outputs
        for i, m in enumerate(self.model):
            if hasattr(m, 'f') and m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, i, save_dir=visualize)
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
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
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
        m = self.model[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):  # from
            b = mi.bias.view(m.na, -1)  # conv.bias(255) to (3,85)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            b.data[:, 5: 5 + m.nc] += (
                math.log(0.6 / (m.nc - 0.99999)) if cf is None else torch.log(cf / cf.sum())
            )  # cls
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)


class ClassificationModel2(BaseModel):
    # YOLOv5 detection model

    def __init__(self, cfg="", ch=3, nc=None, anchors=None):
        """Initializes YOLOv5 model with configuration file, input channels, number of classes, and custom anchors."""
        super().__init__()

        # ancher
        if anchors is None:
            anchors = [[10, 13, 16, 30, 33, 23]
                , [30, 61, 62, 45, 59, 119]
                , [116, 90, 156, 198, 373, 326]]

        # Define Model
        concat1 = Concat(1)
        concat2 = Concat(1)
        concat3 = Concat(1)
        concat4 = Concat(1)
        detect = Detect(nc, anchors, [64, 128, 256])
        cbam1 = CBAM(256)
        cbam2 = CBAM(512)
        cbam3 = CBAM(1024)
        detect2 = Detect(nc, anchors, [64, 128, 256], confidenceOutput=True)  # Another detect layer in model2
        multiplier1 = Multiplier(0)
        multiplier2 = Multiplier(1)
        multiplier3 = Multiplier(2)
        upsample1 = Multi()
        downsample1 = Multi2()
        concat5 = Concat(1)
        avg_pool = nn.AdaptiveAvgPool2d(1)
        fc1 = nn.Linear(256, 128)  # Example: input size is 256 (from avg_pool output), output size is 128
        fc2 = nn.Linear(128, 2)  # nc: number of classes, typically used as the final layer
        flatten = nn.Flatten()  # Flatten layer to flatten the avg_pool output
        softmax = nn.Softmax(dim=1)


        concat1.f = [-1, 9]
        concat2.f = [-1, 7]
        concat3.f = [-1, 17]
        concat4.f = [-1, 13]
        detect.f = [20, 23, 26]
        cbam1.f = [7]
        cbam2.f = [9]
        cbam3.f = [11]
        detect2.f = [20, 23, 26]
        multiplier1.f = [28, 31]
        multiplier2.f = [29, 31]
        multiplier3.f = [30, 31]
        upsample1.f = [32, 33]
        downsample1.f = [34, 33]
        concat5.f = [33, 35, 36]
        avg_pool.f = [37]
        fc1.f = [38]
        fc2.f = [39]
        flatten.f = [40]
        softmax.f = [41]

        self.model = nn.Sequential(

            # backbone
            Stem(ch, 8, 3, 2),  # [0-stem] =>          in:3 out:8 kernel:3 stride:1
            FusedMBConv(8, 8, 3, 1, 1),  # [1-FusedMBConv] =>   in:8 out:8 kernel:3 stride:1 expansion: 1
            FusedMBConv(8, 16, 3, 2, 4),  # [2-FusedMBConv] =>   in:8 out:16 kernel:3 stride:2 expansion: 4
            FusedMBConv(16, 16, 3, 1, 4),  # [3-FusedMBConv] =>   in:16 out:16 kernel:3 stride:1 expansion: 4
            FusedMBConv(16, 16, 3, 2, 4),  # [4-FusedMBConv] =>   in:16 out:16 kernel:3 stride:2 expansion: 4
            FusedMBConv(16, 16, 3, 1, 4),  # [5-FusedMBConv] =>   in:16 out:16 kernel:3 stride:1 expansion: 4
            MBConv(16, 8, 3, 2, 4),  # [6-MBConv] =>        in:16 out:8 kernel:3 stride:2 expansion: 4
            nn.Sequential  # [7-MBConv]=>         in:8 out:8 kernel:3 stride:1 expansion: 4
                (
                MBConv(8, 8, 3, 1, 4),
                MBConv(8, 8, 3, 1, 4)
            ),
            MBConv(8, 16, 3, 2, 6),  # [8-MBConv]= >        in:8 out:16 kernel:3 stride:2 expansion: 6
            nn.Sequential  # [9-MBConv]= >        in:16 out:16 kernel:3 stride:1 expansion: 6
                (
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6),
                MBConv(16, 16, 3, 1, 6)
            ),
            MBConv(16, 16, 3, 2, 4),  # [10-MBConv]= >       in:16 out:16 kernel:3 stride:2 expansion: 4
            nn.Sequential(  # [11-MBConv]= >       in:16 out:16 kernel:3 stride:1 expansion: 4
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4),
                MBConv(16, 16, 3, 1, 4)
            ),
            SPPF(16, 256, 5),  # [12-SPPF]= >         in:16 out:256 kernel:5

            # head
            Conv(256, 128, 1, 1),  # [13-Conv]= >         in:256 out:128 kernel:1 stride:1
            nn.Upsample(None, 2, 'nearest'),  # [14-Upsample]= >     scale : 2
            concat1,  # [15-Concat]= >       dimension : 1  [9 + -1]
            C3(144, 128, 1, False),  # [16-C3]= >           in:144 out:128 Bottleneck count: 1, sumInput : False

            Conv(128, 64, 1, 1),  # [17-Conv]= >         in:128 out:64 kernel:1 stride:1
            nn.Upsample(None, 2, 'nearest'),  # [18-Upsample]= >     scale : 2
            concat2,  # [19-Concat]= >       dimension : 1 => [7 + -1]
            C3(72, 64, 1, False),  # [20-C3]= >           in:72 out:64 Bottleneck count: 1, sumInput : False

            Conv(64, 64, 3, 2),  # [21-Conv]= >         in:64 out:64 kernel:3 stride:2
            concat3,  # [22-Concat]= >       dimension : 1 => [17 + -1]
            C3(128, 128, 1, False),  # [23-C3]= >           in:128 out:128 Bottleneck count: 1, sumInput : False

            Conv(128, 128, 3, 2),  # [24-Conv]= >         in:128 out:128 kernel:3 stride:2
            concat4,  # [25-Concat]= >       dimension : 1 => [13 + -1]
            C3(256, 256, 1, False),  # [26-C3]= >           in:256 out:256 Bottleneck count: 1, sumInput : False

            detect  # [27-Detect]= >       [20, 23, 26]
        )

        self.model2 = nn.Sequential(
            cbam1,  # 28
            cbam2,  # 39
            cbam3,  # 30
            detect2, #31
            # print('detect2 detect2 detect2 detect2', detect2),
            multiplier1,#32
            multiplier2,#33
            multiplier3,#34
            upsample1, #35
            downsample1, #36
            concat5, #37
            avg_pool,
            flatten,  # Flatten the output of avg_pool
            fc1,  # First fully connected layer
            fc2,  # Second fully connected layer (final)
            softmax,  # Apply softmax to get class probabilities

        )

        self.save = [7, 9, 11, 13, 17, 20, 23, 26, 27, 42]  # savelist
        self.names = [str(i) for i in range(nc)]
        self.inplace = True
        # Build strides, anchors
        m = self.model[-1]  # Detect()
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

    def _forward_once(self, x, profile=False, visualize=False):

        """Performs a forward pass on the YOLOv5 model, enabling profiling and feature visualization options."""
        y, dt = [], []  # outputs
        for i, m in enumerate(self.model):
            if hasattr(m, 'f') and m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, i, save_dir=visualize)

        # y, dt = [], []  # outputs
        for i, m in enumerate(self.model2, start=28):
            if hasattr(m, 'f') and m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, i, save_dir=visualize)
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
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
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
        m = self.model[-1]  # Detect() module
        for mi, s in zip(m.m, m.stride):  # from
            b = mi.bias.view(m.na, -1)  # conv.bias(255) to (3,85)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)  # obj (8 objects per 640 image)
            b.data[:, 5: 5 + m.nc] += (
                math.log(0.6 / (m.nc - 0.99999)) if cf is None else torch.log(cf / cf.sum())
            )  # cls
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

