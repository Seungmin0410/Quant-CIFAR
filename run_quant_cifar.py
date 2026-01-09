import argparse
import random # 무작위값 가져오기
from typing import Dict, Tuple

import torch # PyTorch 의 메인 라이브러리 (딥러닝 프레임워크)
import torch.nn as nn # PyTorch 안에서 neural network 부분
import torch.nn.functional as F
import torch.optim as optim
from torchmetrics.classification import MulticlassAccuracy
from torchvision import datasets, transforms, models
from rich.console import Console

console = Console()

# -----------------------------
# Fake Quantization (with STE)
# -----------------------------
class FakeQuant(nn.Module):
    """간단한 per-tensor 대칭형 fake-quant + STE(backward는 x로 grad 전달)."""
    def __init__(self, bits: int):
        super().__init__()
        assert 2 <= bits <= 16
        self.bits = bits

    def forward(self, x):
        # FP16 이상은 양자화 생략
        if self.bits >= 16:
            return x

        # 대칭형 quant 범위 (예: 4bit => [-8, 7])
        qmax = (1 << (self.bits - 1)) - 1
        qmin = - (1 << (self.bits - 1))

        # scale 추정: per-tensor, symmetric
        # 통계만 쓰므로 detach (grad 불필요)
        maxv = x.detach().abs().max()
        scale = maxv / qmax if maxv > 0 else torch.tensor(1.0, dtype=x.dtype, device=x.device)

        # forward: 양자화된 값 y 사용
        x_int = torch.clamp(
            torch.round(x / scale), qmin, qmax
        )  # torch.round 로 실수를 정수로, 범위 밖은 끝값으로 클램프
        y = x_int * scale

        # backward: grad는 x로 통과(∂y/∂x ≈ 1) => STE
        return x + (y - x).detach()


class QConv2d(nn.Conv2d):
    """Conv2d에 fake-quant 적용 (입력/가중치, 선택적으로 출력)."""
    def __init__(self, *args, a_bits: int = 8, w_bits: int = 8, post_act_bits: int = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.aq_in = FakeQuant(a_bits)
        self.wq = FakeQuant(w_bits)
        self.aq_out = FakeQuant(post_act_bits) if post_act_bits is not None else None

    def forward(self, x):
        x = self.aq_in(x)
        w = self.wq(self.weight)
        out = F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.aq_out:
            out = self.aq_out(out)
        return out


class QLinear(nn.Linear):
    def __init__(self, *args, a_bits: int = 8, w_bits: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.aq_in = FakeQuant(a_bits)
        self.wq = FakeQuant(w_bits)

    def forward(self, x):
        x = self.aq_in(x)
        w = self.wq(self.weight)
        return F.linear(x, w, self.bias)


# -----------------------------
# CIFAR-10 ResNet18 (CIFAR용)
# -----------------------------
class CIFARResNet18(nn.Module):
    """ResNet18을 CIFAR-10(32x32)에 맞게 변형하여 Quant 모듈로 치환."""
    def __init__(self, bit_schedule: Dict[str, Tuple[int,int]]):
        super().__init__()
        base = models.resnet18(weights=None)

        # stem 수정: 3x3, s=1, p=1 / maxpool 제거
        c_a, c_w = bit_schedule.get("conv1", (4, 4))
        self.conv1 = QConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False,
                             a_bits=c_a, w_bits=c_w)
        self.bn1 = base.bn1
        self.relu = base.relu

        # layer1~4의 BasicBlock 내부 conv를 양자화 버전으로 교체
        self.layer1 = self._quant_layer(base.layer1, "layer1", bit_schedule)
        self.layer2 = self._quant_layer(base.layer2, "layer2", bit_schedule)
        self.layer3 = self._quant_layer(base.layer3, "layer3", bit_schedule)
        self.layer4 = self._quant_layer(base.layer4, "layer4", bit_schedule)
        self.avgpool = base.avgpool

        fc_a, fc_w = bit_schedule.get("fc", (4, 4))
        self.fc = QLinear(512, 10, a_bits=fc_a, w_bits=fc_w)

    def _quant_layer(self, layer: nn.Sequential, name: str, bit_schedule: Dict[str, Tuple[int,int]]):
        a_bits, w_bits = bit_schedule.get(name, (4, 4))
        new_blocks = []
        for b in layer:
            conv1 = QConv2d(b.conv1.in_channels, b.conv1.out_channels,
                            kernel_size=b.conv1.kernel_size, stride=b.conv1.stride,
                            padding=b.conv1.padding, bias=False, a_bits=a_bits, w_bits=w_bits)
            conv2 = QConv2d(b.conv2.in_channels, b.conv2.out_channels,
                            kernel_size=b.conv2.kernel_size, stride=b.conv2.stride,
                            padding=b.conv2.padding, bias=False, a_bits=a_bits, w_bits=w_bits)
            new_b = nn.Module()
            new_b.conv1, new_b.bn1, new_b.relu = conv1, b.bn1, b.relu
            new_b.conv2, new_b.bn2 = conv2, b.bn2
            new_b.downsample = None
            if b.downsample is not None:
                ds = []
                for m in b.downsample:
                    if isinstance(m, nn.Conv2d):
                        ds.append(QConv2d(m.in_channels, m.out_channels,
                                          kernel_size=m.kernel_size, stride=m.stride,
                                          padding=m.padding, bias=False,
                                          a_bits=a_bits, w_bits=w_bits))
                    else:
                        ds.append(m)
                new_b.downsample = nn.Sequential(*ds)

            def fwd(_self, x):
                identity = x
                out = _self.conv1(x); out = _self.bn1(out); out = _self.relu(out)
                out = _self.conv2(out); out = _self.bn2(out)
                if _self.downsample is not None:
                    identity = _self.downsample(x)
                out += identity
                out = _self.relu(out)
                return out

            new_b.forward = fwd.__get__(new_b, nn.Module)
            new_blocks.append(new_b)
        return nn.Sequential(*new_blocks)

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# -----------------------------
# Bit Schedule Presets
# -----------------------------
def make_bit_schedule(scheme: str) -> Dict[str, Tuple[int,int]]:
    names = ["conv1","layer1","layer2","layer3","layer4","fc"]

    if scheme == "all4":
        # 전체 4비트
        return {k: (4, 4) for k in names}

    elif scheme == "edge8":
        # conv1, layer1, fc만 8비트, 나머지는 4비트
        b = {k: (4, 4) for k in names}
        b["conv1"] = (8, 8)
        b["layer1"] = (8, 8)
        b["fc"] = (8, 8)
        return b

    elif scheme == "all8":
        # 전체 8비트
        return {k: (8, 8) for k in names}

    elif scheme == "fp32":
        # 참고용: 양자화 없이 baseline 확인 (bits>=16 취급)
        return {k: (16, 16) for k in names}

    else:
        raise ValueError(f"Unknown scheme: {scheme}")


# -----------------------------
# Data & Training
# -----------------------------
def get_loaders(data_root: str, batch_size: int, num_workers: int = 0):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.CIFAR10(root=data_root, train=True,  download=True, transform=tf_train)
    test_ds  = datasets.CIFAR10(root=data_root, train=False, download=True, transform=tf_test)
    train_ld = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                           num_workers=num_workers, pin_memory=True)
    test_ld  = torch.utils.data.DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                                           num_workers=num_workers, pin_memory=True)
    return train_ld, test_ld


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def train_one_epoch(model, loader, optimizer, device, max_batches=None):
    model.train()
    total_loss, seen = 0.0, 0
    acc = MulticlassAccuracy(num_classes=10).to(device)
    for i, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        acc.update(logits, y)
        seen += x.size(0)
        if max_batches and i >= max_batches:
            break
    return total_loss / max(seen, 1), acc.compute().item()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, seen = 0.0, 0
    acc = MulticlassAccuracy(num_classes=10).to(device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * x.size(0)
        acc.update(logits, y)
        seen += x.size(0)
    return total_loss / max(seen, 1), acc.compute().item()


# -----------------------------
# Main
# -----------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scheme", type=str,
                   choices=["all4","edge8","all8","fp32"],
                   required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-train-batches", type=int, default=100,
                   help="학습에서 사용할 최대 배치 수 (0이면 전체 사용)")
    args = p.parse_args()

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    console.rule(f"[bold]CIFAR-10 Quantization[/] | scheme={args.scheme} | device={device}")

    train_ld, test_ld = get_loaders(args.data_root, args.batch_size, args.num_workers)
    bit_schedule = make_bit_schedule(args.scheme)
    model = CIFARResNet18(bit_schedule).to(device)

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_ld, optimizer, device,
                                          max_batches=args.max_train_batches)
        te_loss, te_acc = evaluate(model, test_ld, device)
        scheduler.step()
        best_acc = max(best_acc, te_acc)
        console.print(f"[Epoch {epoch:03d}] "
                      f"train_loss={tr_loss:.4f} acc={tr_acc*100:5.2f}% | "
                      f"test_loss={te_loss:.4f} acc={te_acc*100:5.2f}% "
                      f"(best={best_acc*100:5.2f}%)")

    console.rule(f"[bold]Done[/] | Best Test Acc = {best_acc*100:.2f}%")

if __name__ == "__main__":
    main()
