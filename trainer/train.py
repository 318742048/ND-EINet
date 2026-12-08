"""Trainer for ND-EINet.

Model selection uses validation Macro-F1; the test decision threshold is 0.5.
"""
import copy
import json
import os

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, recall_score, roc_auc_score, average_precision_score,
)
from tensorboardX import SummaryWriter
from tqdm import tqdm


class Trainer:
    def __init__(self, bundle, args):
        self.epochs = args.epochs
        self.device = args.device
        self.patience = args.patience

        log_dir = os.path.join("logs", "run", args.run_time, f"fold_{args.fold}")
        self.writer = SummaryWriter(log_dir)

        self.bundle = bundle
        self.model = bundle.model
        self.criterion = bundle.criterion
        self.optimizer = bundle.optimizer
        self.scheduler = bundle.scheduler
        self.config = bundle.config
        self.args = args

        self.val_criterion = nn.CrossEntropyLoss().to(self.device)

        self.model.to(self.device)
        if isinstance(self.criterion, nn.Module):
            self.criterion.to(self.device)

        self.ckpt_dir = None
        if getattr(args, 'save_ckpt', False):
            self.ckpt_dir = os.path.join(
                "logs", "checkpoints", args.dataset,
                args.run_time, f"fold_{args.fold}",
            )

        self.best_model_state = None
        self.early_stop_counter = 0
        self.global_step = 0
        self.result = {}

        self.train_loss = 0.0
        self.train_acc = 0.0
        self.loss_dict_avg = {}
        self.val_loss = 0.0
        self.val_acc = 0.0
        self.val_macro_f1 = 0.0
        self.val_balanced_acc = 0.0
        self.history = []

    @staticmethod
    def _grad_norm(parameters):
        total = 0.0
        for parameter in parameters:
            if parameter.grad is not None:
                total += parameter.grad.detach().float().pow(2).sum().item()
        return total ** 0.5

    def _gradient_diagnostics(self):
        groups = {
            "grad_gcn": getattr(self.model, "gcn", None),
            "grad_mamba": getattr(self.model, "mamba", None),
            "grad_shared": getattr(self.model, "shared_fc1", None),
            "grad_e_head": getattr(self.model, "E_head", None),
            "grad_i_head": getattr(self.model, "I_head", None),
            "grad_decoder": getattr(self.model, "decoder", None),
            "grad_classifier": getattr(self.model, "cls", None),
        }
        values = {}
        for name, module in groups.items():
            values[name] = self._grad_norm(module.parameters()) if module is not None else 0.0
        for name in ("dt", "K_couple", "I_ext"):
            parameter = getattr(self.model, name, None)
            values[f"grad_{name.lower()}"] = (
                float(parameter.grad.detach().float().norm().item())
                if parameter is not None and parameter.grad is not None else 0.0
            )
        return values

    @staticmethod
    def _extract_logits(tensor_or_seq):
        return tensor_or_seq[0] if isinstance(tensor_or_seq, (tuple, list)) else tensor_or_seq

    def _train_one_epoch(self, train_loader, epoch):
        self.model.train()
        if isinstance(self.criterion, nn.Module):
            self.criterion.train()

        total_loss = 0.0
        correct = 0
        total = 0
        loss_dict_accum = {}
        diagnostics_accum = {}

        num_batches = len(train_loader)
        for batch_idx, (x, targets) in enumerate(train_loader):
            if hasattr(self.criterion, 'set_train_progress'):
                self.criterion.set_train_progress(epoch, batch_idx, num_batches)
            x = x.to(self.device, non_blocking=True)
            targets = [t.to(self.device, non_blocking=True) for t in targets]
            y = targets[0]
            sub_idx = targets[1]

            outputs = self.model(x, sub_idx)

            self.optimizer.zero_grad(set_to_none=True)
            loss, loss_dict = self.criterion(outputs, targets)

            loss.backward()
            if getattr(self.args, 'diagnostics', False):
                for key, value in self._gradient_diagnostics().items():
                    diagnostics_accum[key] = diagnostics_accum.get(key, 0.0) + value
            grad_clip_norm = getattr(self.args, 'grad_clip_norm', 1.0)
            total_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=grad_clip_norm
            )
            if getattr(self.args, 'diagnostics', False):
                diagnostics_accum["grad_total_preclip"] = (
                    diagnostics_accum.get("grad_total_preclip", 0.0)
                    + float(total_grad_norm.item())
                )
                diagnostics_accum["grad_clip_fraction"] = (
                    diagnostics_accum.get("grad_clip_fraction", 0.0)
                    + float(total_grad_norm.item() > grad_clip_norm)
                )
            self.optimizer.step()

            total_loss += loss.item()

            logits = self._extract_logits(outputs)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            if loss_dict:
                for k, v in loss_dict.items():
                    val = v.item() if hasattr(v, 'item') else float(v)
                    loss_dict_accum[k] = loss_dict_accum.get(k, 0.0) + val

            self.global_step += 1

        n = len(train_loader)
        self.train_loss = round(total_loss / n, 4)
        self.train_acc = round(correct / total, 5)
        self.loss_dict_avg = {k: round(v / n, 4) for k, v in loss_dict_accum.items()}
        if getattr(self.args, 'diagnostics', False):
            self.loss_dict_avg.update({
                key: round(value / n, 6)
                for key, value in diagnostics_accum.items()
            })
            if hasattr(self.model, 'dt'):
                self.loss_dict_avg['dt'] = float(self.model.dt.detach().cpu().item())

    def _validate_one_epoch(self, val_loader):
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for x, targets in val_loader:
                x = x.to(self.device, non_blocking=True)
                y = self._extract_logits(targets)
                y = y.to(self.device, non_blocking=True)
                sub_idx = targets[1].to(self.device, non_blocking=True)

                outputs = self.model(x, sub_idx)
                logits = self._extract_logits(outputs)

                loss = self.val_criterion(logits, y.long())
                total_loss += loss.item()

                preds = torch.argmax(logits, dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                all_preds.append(preds.cpu())
                all_labels.append(y.cpu())

        self.val_loss = round(total_loss / max(len(val_loader), 1), 5)
        self.val_acc = round(correct / total, 5) if total > 0 else 0.0
        if total > 0:
            all_preds = torch.cat(all_preds).numpy()
            all_labels = torch.cat(all_labels).numpy()
            self.val_macro_f1 = float(f1_score(
                all_labels, all_preds, average="macro", zero_division=0
            ))
            self.val_balanced_acc = float(balanced_accuracy_score(all_labels, all_preds))

    def _collect_probabilities(self, loader):
        self.model.load_state_dict(self.best_model_state)
        self.model.eval()
        all_probs, all_preds, all_labels = [], [], []

        with torch.no_grad():
            for x, targets in loader:
                x = x.to(self.device, non_blocking=True)
                y = targets[0].to(self.device, non_blocking=True)
                sub_idx = targets[1].to(self.device, non_blocking=True)

                outputs = self.model(x, sub_idx)
                logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs

                probs = torch.softmax(logits, dim=1)[:, 1]
                all_probs.append(probs.cpu())
                all_preds.append(torch.argmax(logits, dim=1).cpu())
                all_labels.append(y.cpu())

        return (
            torch.cat(all_probs).numpy(),
            torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
        )

    def test(self, test_loader, decision_threshold=0.5):
        probabilities, _, all_labels = self._collect_probabilities(test_loader)
        all_preds = (probabilities >= decision_threshold).astype(int)

        acc = float(accuracy_score(all_labels, all_preds))
        f1 = float(f1_score(all_labels, all_preds, average="binary", zero_division=0))
        macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
        balanced_acc = float(balanced_accuracy_score(all_labels, all_preds))
        recalls = recall_score(all_labels, all_preds, labels=[0, 1],
                               average=None, zero_division=0)
        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1]).tolist()
        positive_rate = float((all_preds == 1).mean())
        try:
            roc_auc = float(roc_auc_score(all_labels, probabilities))
            pr_auc = float(average_precision_score(all_labels, probabilities))
        except ValueError:
            roc_auc = float("nan")
            pr_auc = float("nan")

        self.result["test_acc"] = acc
        self.result["test_f1"] = f1
        self.result["test_macro_f1"] = macro_f1
        self.result["test_balanced_acc"] = balanced_acc
        self.result["test_recall_0"] = float(recalls[0])
        self.result["test_recall_1"] = float(recalls[1])
        self.result["test_positive_rate"] = positive_rate
        self.result["test_confusion_matrix"] = cm
        self.result["test_roc_auc"] = roc_auc
        self.result["test_pr_auc"] = pr_auc
        self.result["decision_threshold"] = float(decision_threshold)
        return acc, f1

    def _cache_best_model(self, epoch):
        self.best_model_state = copy.deepcopy(self.model.state_dict())
        self.result = {
            "epoch": epoch + 1,
            "train_acc": self.train_acc,
            "train_loss": self.train_loss,
            "val_acc": self.val_acc,
            "val_loss": self.val_loss,
            "val_macro_f1": self.val_macro_f1,
            "val_balanced_acc": self.val_balanced_acc,
        }
        if hasattr(self.model, 'dt'):
            self.result["best_dt"] = float(self.model.dt.detach().cpu().item())
        if self.ckpt_dir is not None:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            path = os.path.join(self.ckpt_dir, "best.pt")
            torch.save({
                'model_state_dict': self.best_model_state,
                'config': copy.deepcopy(self.config),
                'args': vars(self.args).copy(),
                'epoch': epoch + 1,
                'val_acc': self.val_acc,
                'train_acc': self.train_acc,
                'train_loss': self.train_loss,
                'val_loss': self.val_loss,
                'val_macro_f1': self.val_macro_f1,
                'val_balanced_acc': self.val_balanced_acc,
                'best_dt': self.result.get('best_dt'),
            }, path)

    def _save_diagnostics(self, best_epoch):
        if not getattr(self.args, 'diagnostics', False):
            return
        out_dir = os.path.join("logs", "diagnostics", self.args.run_time)
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "dataset": self.args.dataset,
            "method": self.args.method,
            "fold": self.args.fold + 1,
            "grad_clip_norm": getattr(self.args, "grad_clip_norm", 1.0),
            "lambda_recon": self.criterion.lambda_recon,
            "best_epoch": best_epoch,
            "best_dt": self.result.get("best_dt"),
            "final_dt": self.result.get("final_dt"),
            "history": self.history,
        }
        with open(os.path.join(out_dir, f"fold_{self.args.fold + 1}.json"),
                  "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def train(self, train_loader, val_loader):
        print(f'\nStart training on {self.device} for {self.epochs} epochs')

        # Fixed model-selection metric: validation Macro-F1.
        metric_attr = 'val_macro_f1'
        best_score = float('-inf')
        best_epoch = 0
        pbar = tqdm(range(self.epochs), desc="Training", unit="epoch")

        for epoch in pbar:
            self._train_one_epoch(train_loader, epoch)
            self._validate_one_epoch(val_loader)

            if hasattr(self.model, 'step'):
                self.model.step()
            if self.scheduler is not None:
                self.scheduler.step()

            pbar.set_postfix({
                'tr_acc': f'{self.train_acc:.4f}',
                'tr_loss': f'{self.train_loss:.4f}',
                'val_acc': f'{self.val_acc:.4f}',
                'val_loss': f'{self.val_loss:.4f}',
                'best': f'{best_score:.4f}@{best_epoch}',
            })

            if self.writer:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.writer.add_scalar('parameter/lr', current_lr, global_step=epoch)
                self.writer.add_scalar('val/loss', self.val_loss, epoch)
                self.writer.add_scalar('val/acc', self.val_acc, epoch)
                self.writer.add_scalar('val/macro_f1', self.val_macro_f1, epoch)
                self.writer.add_scalar('val/balanced_acc', self.val_balanced_acc, epoch)
                self.writer.add_scalar('train/acc', self.train_acc, epoch)
                self.writer.add_scalar('train/total_loss', self.train_loss, epoch)
                for k, v in self.loss_dict_avg.items():
                    self.writer.add_scalar(f'train/{k}', v, epoch)

            if getattr(self.args, 'diagnostics', False):
                self.history.append({
                    "epoch": epoch + 1,
                    "train_acc": self.train_acc,
                    "train_loss": self.train_loss,
                    "val_acc": self.val_acc,
                    "val_loss": self.val_loss,
                    "val_macro_f1": self.val_macro_f1,
                    "val_balanced_acc": self.val_balanced_acc,
                    **self.loss_dict_avg,
                })

            current_score = getattr(self, metric_attr)
            if current_score > best_score:
                best_score = current_score
                best_epoch = epoch + 1
                self.early_stop_counter = 0
                self._cache_best_model(epoch)
            else:
                if self.patience is not None:
                    self.early_stop_counter += 1
                    if self.early_stop_counter >= self.patience:
                        break

        if self.writer:
            self.writer.close()

        if hasattr(self.model, 'dt'):
            self.result["final_dt"] = float(self.model.dt.detach().cpu().item())
            if self.best_model_state is not None and "dt" in self.best_model_state:
                self.result["best_dt"] = float(
                    self.best_model_state["dt"].detach().cpu().item()
                )
        self._save_diagnostics(best_epoch)

        print(f'Training completed! Best val_macro_f1={best_score:.4f}')
        return self.best_model_state

    @staticmethod
    def load_checkpoint(path, model):
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        return ckpt
