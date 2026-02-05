import argparse
import math
import random
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import torch
import torch.nn as nn
from model import MVMHCDA
from utils import build_heterograph, sort_matrix, FocalLoss,InfoNCE
import colorama
from colorama import Fore
from hypergrl_module import prepare_hypergraph_features
from sklearn.metrics import auc
from matplotlib.patches import Rectangle

colorama.init(autoreset=True)

parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='Disables CUDA training.')
parser.add_argument('--seed', type=int, default=2022, help='Random seed.')
parser.add_argument('--epochs', type=int, default=300,
                    help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.0001,
                    help='Learning rate.')
parser.add_argument('--weight_decay', type=float, default=1e-7,
                    help='Weight decay (L2 loss on parameters).')
parser.add_argument('--drop_rate', type=float, default=0.1,
                    help='Dropout rate')
parser.add_argument('--hidden', type=int, default=256,
                    help='Dimension of representations')
parser.add_argument('--heads', type=int, default=8,
                    help='Number of attention heads in GATv2Conv')

parser.add_argument('--decision', type=str, default='topk',
                    choices=['topk', 'topp', 'threshold'],
                    help='测试阶段的二值化决策方式：topk / topp / threshold')
parser.add_argument('--per', type=str, default='disease',
                    choices=['disease', 'circ'],
                    help='TopK/Topp 的应用维度：按疾病列(disease)或按 circ 行(circ)')
parser.add_argument('--topk', type=int, default=30,
                    help='Top-K 中的 K（仅在 --decision=topk 时生效）')
parser.add_argument('--topp', type=float, default=0.10,
                    help='Top-p 中的 p 比例（0~1，仅在 --decision=topp 时生效）')
parser.add_argument('--min_prob', type=float, default=0.5,
                    help='可选：最低概率门槛。小于该值的候选将被屏蔽，不参与 TopK/Topp 竞争（0 表示不启用）')

parser.add_argument('--contrast_t', type=float, default=0.5,
                    help='InfoNCE 温度 tau')
parser.add_argument('--contrast_lambda', type=float, default=0,
                    help='对比损失的权重 λ_contrast，0 表示完全关闭')
parser.add_argument('--contrast_max_pairs', type=int, default=4096,
                    help='每步用于 InfoNCE 的正样本上限（关闭对比学习时无效）')



def print_fold_info(fold_num, total_folds=5):
    print(f"\n{Fore.MAGENTA}{'=' * 20} 第 {fold_num}/{total_folds} 折交叉验证 {'=' * 20}")
    print(f"{Fore.CYAN}开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def print_training_progress(epoch, total_epochs, loss, elapsed_time, eta=None):
    progress = (epoch + 1) / total_epochs * 100
    bar_length = 30
    filled_length = int(bar_length * (epoch + 1) // total_epochs)
    bar = '█' * filled_length + '░' * (bar_length - filled_length)

    print(f"\r{Fore.BLUE}训练进度: [{bar}] {progress:.1f}% | "
          f"Epoch {epoch + 1:3d}/{total_epochs} | "
          f"Loss: {Fore.RED}{loss:.4f} | "
          f"用时: {Fore.GREEN}{elapsed_time:.1f}s", end="")

    if eta:
        print(f" | 预计剩余: {Fore.YELLOW}{eta:.1f}s", end="")
    print()


def print_evaluation_results(fold_num, auc, aupr, top_results):
    print(f"\n{Fore.GREEN}{'=' * 20} 第 {fold_num} 折评估结果 {'=' * 20}")
    print(f"{Fore.CYAN}AUC:  {Fore.WHITE}{auc:.4f}")
    print(f"{Fore.CYAN}AUPR: {Fore.WHITE}{aupr:.4f}")
    print(f"{Fore.YELLOW}Top-K 预测结果:")
    for k, count in top_results.items():
        print(f"  Top-{k:3d}: {Fore.GREEN}{count:3d} 个正样本")
    print(f"{Fore.GREEN}{'=' * 50}")


def print_final_results(mean_metrics, roc_auc, aupr):
    print(f"\n{Fore.MAGENTA}{'=' * 20} 五折交叉验证最终结果 {'=' * 20}")
    print(f"{Fore.CYAN}平均AUC: {Fore.WHITE}{roc_auc:.4f}")
    print(f"{Fore.CYAN}平均AUPR: {Fore.WHITE}{aupr:.4f}")
    print(f"{Fore.CYAN}平均准确率: {Fore.WHITE}{mean_metrics['accuracy']:.4f}")
    print(f"{Fore.CYAN}平均精确率: {Fore.WHITE}{mean_metrics['precision']:.4f}")
    print(f"{Fore.CYAN}平均召回率: {Fore.WHITE}{mean_metrics['recall']:.4f}")
    print(f"{Fore.CYAN}平均F1分数: {Fore.WHITE}{mean_metrics['f1']:.4f}")
    print(f"{Fore.CYAN}平均MCC:   {Fore.WHITE}{mean_metrics['mcc']:.4f}")
    print(f"{Fore.MAGENTA}{'=' * 50}")


def _confusion_and_metrics_from_preds(labels_np, pred_np):
    TP = int(np.sum((pred_np == 1) & (labels_np == 1)))
    FP = int(np.sum((pred_np == 1) & (labels_np == 0)))
    FN = int(np.sum((pred_np == 0) & (labels_np == 1)))
    TN = int(np.sum((pred_np == 0) & (labels_np == 0)))
    precision = TP / (TP + FP + 1e-12)
    recall    = TP / (TP + FN + 1e-12)
    accuracy  = (TP + TN) / (TP + TN + FP + FN + 1e-12)
    F1        = (2 * precision * recall) / (precision + recall + 1e-12)
    mcc_num = TP * TN - FP * FN
    mcc_den = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) + 1e-12
    MCC = mcc_num / mcc_den
    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision": precision, "recall": recall,
        "accuracy": accuracy, "F1": F1, "mcc": MCC
    }

def _make_pos_weight_from_batch(y_tensor, min_w=1.0, max_w=50.0):
    with torch.no_grad():
        y = y_tensor.float().view(-1)
        n_pos = float(y.sum().item())
        n_all = float(y.numel())
        n_neg = max(0.0, n_all - n_pos)
        w = n_neg / max(n_pos, 1.0)
        w = max(min_w, min(max_w, w))
        return torch.tensor([w], device=y_tensor.device, dtype=torch.float32)

def _linear_index_pairs(n_rows, n_cols, pairs):
    return np.array([r * n_cols + c for r, c in pairs], dtype=np.int64)

def _sample_balanced_negatives(A_bin, test_pos_pairs, rng, max_trials=10):
    R, D = A_bin.shape
    pos_set = set(test_pos_pairs)
    n_pos = len(test_pos_pairs)
    neg_pairs = set()
    trials = 0
    while len(neg_pairs) < n_pos and trials < max_trials:
        need = n_pos - len(neg_pairs)
        cand_r = rng.integers(0, R, size=need * 3, dtype=np.int64)
        cand_c = rng.integers(0, D, size=need * 3, dtype=np.int64)
        for r, c in zip(cand_r, cand_c):
            if A_bin[r, c] != 1 and (r, c) not in pos_set:
                neg_pairs.add((int(r), int(c)))
                if len(neg_pairs) == n_pos:
                    break
        trials += 1
    neg_pairs = list(neg_pairs)
    if len(neg_pairs) < n_pos:
        all_zero = np.argwhere(A_bin == 0)
        rng.shuffle(all_zero)
        for r, c in all_zero:
            tup = (int(r), int(c))
            if tup not in pos_set:
                neg_pairs.append(tup)
                if len(neg_pairs) == n_pos:
                    break
    return neg_pairs[:n_pos]

def _pr_curve_and_aupr_from_scores(pos_scores, neg_scores):
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])
    order = np.argsort(-scores)
    labels_sorted = labels[order]

    tp = np.cumsum(labels_sorted == 1)
    fp = np.cumsum(labels_sorted == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec  = tp / np.maximum(tp[-1], 1)

    prec = np.maximum.accumulate(prec[::-1])[::-1]
    aupr = float(np.trapz(prec, rec))
    return rec, prec, aupr


def _closedset_threshold_metrics(pos_scores, neg_scores, target_P=None, beta=1.0):
    scores = np.concatenate([pos_scores, neg_scores]).astype(float)
    labels = np.concatenate([np.ones_like(pos_scores, dtype=int),
                             np.zeros_like(neg_scores, dtype=int)])
    qs = np.linspace(0.01, 0.99, 99)
    cand_q = np.quantile(scores, qs)
    candidates = np.unique(np.r_[cand_q, [1e-9, 0.5, 1 - 1e-9]])

    def confusion_at(th):
        pred = (scores >= th).astype(int)
        TP = int(np.sum((pred == 1) & (labels == 1)))
        FP = int(np.sum((pred == 1) & (labels == 0)))
        FN = int(np.sum((pred == 0) & (labels == 1)))
        TN = int(np.sum((pred == 0) & (labels == 0)))
        return TP, FP, FN, TN

    def metrics_from_confusion(TP, FP, FN, TN):
        P  = TP / (TP + FP + 1e-12)
        R  = TP / (TP + FN + 1e-12)
        F1 = (2 * P * R) / (P + R + 1e-12)
        beta2 = beta * beta
        Fbeta = (1 + beta2) * P * R / (beta2 * P + R + 1e-12)
        Acc = (TP + TN) / (TP + TN + FP + FN + 1e-12)
        num = TP * TN - FP * FN
        den = math.sqrt(max((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN), 1e-12))
        MCC = num / (den + 1e-12)
        return P, R, F1, Fbeta, Acc, MCC

    def feasible_ok(P):
        return (target_P is None) or (P + 1e-12 >= float(target_P))

    best = None
    for th in candidates:
        TP, FP, FN, TN = confusion_at(th)
        P, R, F1, Fbeta, Acc, MCC = metrics_from_confusion(TP, FP, FN, TN)
        if not feasible_ok(P):
            continue

        cur = {"th": float(th), "TP": TP, "FP": FP, "FN": FN, "TN": TN,
               "precision": P, "recall": R, "f1": F1, "fbeta": Fbeta, "acc": Acc, "mcc": MCC}

        if best is None:
            best = cur
        else:
            if (cur["mcc"] > best["mcc"]) \
                    or (abs(cur["mcc"] - best["mcc"]) < 1e-12 and cur["f1"] > best["f1"]) \
                    or (
                    abs(cur["mcc"] - best["mcc"]) < 1e-12 and abs(cur["f1"] - best["f1"]) < 1e-12 and cur["precision"] >
                    best["precision"]):
                best = cur

    if best is None:
        for th in candidates:
            TP, FP, FN, TN = confusion_at(th)
            P, R, F1, Fbeta, Acc, MCC = metrics_from_confusion(TP, FP, FN, TN)
            cur = {"th": float(th), "TP": TP, "FP": FP, "FN": FN, "TN": TN,
                   "precision": P, "recall": R, "f1": F1, "fbeta": Fbeta, "acc": Acc, "mcc": MCC}
            if (best is None) or (cur["mcc"] > best["mcc"]) \
                    or (abs(cur["mcc"] - best["mcc"]) < 1e-12 and cur["f1"] > best["f1"]) \
                    or (
                    abs(cur["mcc"] - best["mcc"]) < 1e-12 and abs(cur["f1"] - best["f1"]) < 1e-12 and cur["precision"] >
                    best["precision"]):
                best = cur

    return best, scores, labels





if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    A = pd.read_csv('./dataset/Association Matrix_2738_275.csv', header=0, index_col=0).values
    circSimi = pd.read_csv('./dataset/circRNA_similarity_fusion_matrix__2738.csv', header=0, index_col=0).values
    disSimi = pd.read_csv('./dataset/disease_similarity_fusion_matrix__275.csv', header=0, index_col=0).values

    circ_feat_pca, dis_feat_pca, H_circ, H_dis = prepare_hypergraph_features(
        circSimi, disSimi, A, device,
        pca_dim=args.hyper_pca_dim,
        var_show=True
    )

    circSimi_mat = torch.from_numpy(circSimi).to(torch.float32)
    disSimi_mat = torch.from_numpy(disSimi).to(torch.float32)


    circrna_disease_matrix = np.copy(A)
    rna_numbers = circrna_disease_matrix.shape[0]
    dis_number = circrna_disease_matrix.shape[1]


    positive_index_tuple = np.where(circrna_disease_matrix == 1)
    positive_index_list = list(zip(positive_index_tuple[0], positive_index_tuple[1]))

    random.shuffle(positive_index_list)

    positive_split = math.ceil(len(positive_index_list) / 5)

    all_tpr = []
    all_fpr = []
    all_recall = []
    all_precision = []
    all_accuracy = []
    all_F1 = []


    seal_recalls = []
    seal_precisions = []


    fold_acc_list = []
    fold_rec_list = []
    fold_pre_list = []
    fold_f1_list = []
    fold_mcc_list = []

    fold_auc_list = []
    fold_aupr_list = []

    oof_probs_list = []
    oof_labels_list = []


    all_gate_logs = []

    fold_metrics = []

    count = 0

    print(f"\n{Fore.YELLOW}开始五折交叉验证...")
    for i in range(0, len(positive_index_list), positive_split):
        count = count + 1
        fold_start_time = time.time()

        print_fold_info(count)

        positive_train_index_to_zero = positive_index_list[i: i + positive_split]
        new_circrna_disease_matrix = circrna_disease_matrix.copy()

        for index in positive_train_index_to_zero:
            new_circrna_disease_matrix[index[0], index[1]] = 0


        new_circrna_disease_matrix_tensor = torch.from_numpy(new_circrna_disease_matrix).to(device)


        roc_circrna_disease_matrix = new_circrna_disease_matrix + circrna_disease_matrix



        g = build_heterograph(new_circrna_disease_matrix, circSimi, disSimi,
                              K=args.topk).to(device)

        circSimi_mat = circSimi_mat.to(device)
        disSimi_mat = disSimi_mat.to(device)


        out_dim = args.hidden
        heads = args.heads

        features_embedding_size = out_dim * heads

        model = MVMHCDA(1405, 126, 128, 8, 0.1, 0.3, 1024).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


        print(f"{Fore.CYAN}开始训练第 {count} 折模型...")

        out_dir = os.path.join("results", f"fold_{count}")
        os.makedirs(out_dir, exist_ok=True)

        model.train()
        losses = []
        start_time = time.time()

        use_amp = False
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        for epoch in range(args.epochs):
            epoch_start = time.time()

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                train_predict_result, train_lable, (zc_pos, zd_pos) = model(
                    g,
                    circSimi_mat, disSimi_mat,
                    circ_feat_pca, dis_feat_pca,
                    H_circ, H_dis,
                    new_circrna_disease_matrix_tensor,
                    train_model=True
                )

            y_batch = train_lable.squeeze().float()
            logits = train_predict_result.float()

            criterion_focal = FocalLoss(gamma=2.0, alpha=0.85, reduction='mean')
            focal_loss = criterion_focal(logits, y_batch)

            criterion_bce = nn.BCEWithLogitsLoss()
            bce_loss = criterion_bce(logits, y_batch)

            lambda_mix = 0.5
            cls_loss = lambda_mix * focal_loss + (1.0 - lambda_mix) * bce_loss

            contrast = InfoNCE(temperature=args.contrast_t, symmetric=True)

            B_all = zc_pos.size(0)
            if args.contrast_max_pairs and args.contrast_max_pairs > 0 and B_all > args.contrast_max_pairs:
                idx = torch.randperm(B_all, device=zc_pos.device)[:args.contrast_max_pairs]
                info_raw = contrast(zc_pos[idx], zd_pos[idx])
                B = int(idx.numel())
            else:
                info_raw = contrast(zc_pos, zd_pos)
                B = int(B_all)


            info_norm = info_raw / max(1.0, math.log(B + 1e-9))


            warmup_epochs = max(1, int(0.3 * args.epochs))
            warm = min(1.0, float((epoch + 1) / warmup_epochs))
            lambda_contrast_eff = warm * args.contrast_lambda

            loss = cls_loss + lambda_contrast_eff * info_norm

            if (not torch.isfinite(train_predict_result).all()) or (not torch.isfinite(loss)):
                optimizer.zero_grad(set_to_none=True)
                for pg in optimizer.param_groups:
                    pg['lr'] = max(pg['lr'] * 0.5, 1e-7)
                print(f"[WARN] epoch {epoch + 1}: 非有限值 (logits/loss)，跳过并降学习率1。")
                continue


            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            losses.append(loss.item())

            alpha = getattr(model, "last_gate_weights", None)
            if alpha is not None:
                a = alpha.detach().float().cpu()
                R = rna_numbers
                m_all = a[:, 0].mean().item()
                h_all = a[:, 1].mean().item()
                m_circ = a[:R, 0].mean().item();
                h_circ = a[:R, 1].mean().item()
                m_dis = a[R:, 0].mean().item();
                h_dis = a[R:, 1].mean().item()

                gate_log["epoch"].append(epoch + 1)
                gate_log["m_overall"].append(m_all);
                gate_log["h_overall"].append(h_all)
                gate_log["m_circ"].append(m_circ);
                gate_log["h_circ"].append(h_circ)
                gate_log["m_dis"].append(m_dis);
                gate_log["h_dis"].append(h_dis)

                if (epoch + 1) % 100 == 0 or epoch == args.epochs - 1:
                    print(f"\n[Gate] epoch {epoch + 1:>4d} | "
                          f"Overall: M={m_all:.3f}, H={h_all:.3f} | "
                          f"Circ: M={m_circ:.3f}, H={h_circ:.3f} | "
                          f"Dis:  M={m_dis:.3f}, H={h_dis:.3f}")

            elapsed_time = time.time() - start_time
            eta = (elapsed_time / (epoch + 1)) * (args.epochs - epoch - 1) if epoch > 0 else 0

            if (epoch + 1) % 100 == 0 or epoch == args.epochs - 1:
                print_training_progress(epoch, args.epochs, loss.item(), elapsed_time, eta)
                print(f"    Cls={cls_loss.item():.4f} | Info(raw)={info_raw.item():.4f} | "
                      f"Info(norm)={info_norm.item():.4f} | B={B} | λ_c={lambda_contrast_eff:.3f}")

        print(f"\n{Fore.GREEN}第 {count} 折训练完成! 总用时: {time.time() - fold_start_time:.1f}s")

        loss_df = pd.DataFrame({
            "epoch": np.arange(1, len(losses) + 1),
            "loss": losses
        })
        loss_csv_path = os.path.join(out_dir, "loss_curve.csv")
        loss_df.to_csv(loss_csv_path, index=False)


        plt.figure(figsize=(8, 5))
        plt.plot(loss_df["epoch"], loss_df["loss"], label="Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Loss Curve (fold {count})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        loss_png_path = os.path.join(out_dir, "loss_curve.png")
        plt.tight_layout()
        plt.savefig(loss_png_path, dpi=200)
        plt.close()


        if len(losses) >= 5:
            w = 5
            kernel = np.ones(w) / w
            smooth = np.convolve(losses, kernel, mode="valid")
            plt.figure(figsize=(8, 5))
            plt.plot(np.arange(w, len(losses) + 1), smooth, label=f"Moving Avg (w={w})")
            plt.xlabel("Epoch")
            plt.ylabel("Loss (smoothed)")
            plt.title(f"Smoothed Loss Curve (fold {count})")
            plt.grid(True, alpha=0.3)
            plt.legend()
            loss_png_smooth_path = os.path.join(out_dir, f"loss_curve_smooth_w{w}.png")
            plt.tight_layout()
            plt.savefig(loss_png_smooth_path, dpi=200)
            plt.close()

        alpha_last = getattr(model, "last_gate_weights", None)
        if alpha_last is not None:
            a_last = alpha_last.detach().float().cpu().numpy()
            plt.figure(figsize=(8, 5))
            plt.hist(a_last[:, 0], bins=30, alpha=0.6, label="Mamba", density=True)
            plt.hist(a_last[:, 1], bins=30, alpha=0.6, label="Hyper", density=True)
            plt.title(f"Gate weight distribution @last epoch (fold {count})")
            plt.xlabel("Gate weight");
            plt.ylabel("Density");
            plt.legend();
            plt.tight_layout()
            plt.savefig(f"gate_hist_last_fold{count}.png", dpi=200)
            plt.close()

        print(f"{Fore.CYAN}开始评估...")
        model.eval()
        with torch.no_grad():
            test_predict_result, test_lable = model(
                g,
                circSimi_mat, disSimi_mat,
                circ_feat_pca, dis_feat_pca,
                H_circ, H_dis,
                new_circrna_disease_matrix_tensor,
                train_model=False
            )

            probs = torch.sigmoid(test_predict_result).detach().cpu().numpy().ravel()
            labels = test_lable.detach().cpu().numpy().ravel().astype(int)

            oof_probs_list.append(probs.astype(np.float64))
            oof_labels_list.append(labels.astype(np.int64))

            test_pos_rc = list(zip(*np.where(roc_circrna_disease_matrix == 1)))

            rng = np.random.default_rng(args.seed + count)
            balanced_negs = _sample_balanced_negatives(new_circrna_disease_matrix, test_pos_rc, rng)

            pos_idx = _linear_index_pairs(rna_numbers, dis_number, test_pos_rc)
            neg_idx = _linear_index_pairs(rna_numbers, dis_number, balanced_negs)
            pos_scores = probs[pos_idx]
            neg_scores = probs[neg_idx]

            seal_recall, seal_precision, seal_aupr = _pr_curve_and_aupr_from_scores(pos_scores, neg_scores)

            fold_aupr = float(seal_aupr)

            seal_recalls.append(seal_recall)
            seal_precisions.append(seal_precision)


            best_closed, eval_scores, eval_labels = _closedset_threshold_metrics(
                pos_scores, neg_scores, target_P=None
            )

            fold_acc_list.append(best_closed["acc"])
            fold_rec_list.append(best_closed["recall"])
            fold_pre_list.append(best_closed["precision"])
            fold_f1_list.append(best_closed["f1"])
            fold_mcc_list.append(best_closed["mcc"])

            fold_metrics.append({
                "fold": count,
                "Accuracy": float(best_closed["acc"]),
                "Precision": float(best_closed["precision"]),
                "Recall": float(best_closed["recall"]),
                "F1": float(best_closed["f1"]),
                "MCC": float(best_closed["mcc"]),
                "best_th": float(best_closed["th"]),
                "TP": int(best_closed["TP"]),
                "FP": int(best_closed["FP"]),
                "FN": int(best_closed["FN"]),
                "TN": int(best_closed["TN"]),
            })

        test_predict_result = torch.sigmoid(test_predict_result)

        prediction_matrix = test_predict_result.view(rna_numbers, dis_number).detach().cpu().numpy()

        zero_matrix = np.zeros(prediction_matrix.shape).astype('int64')
        prediction_matrix_temp = prediction_matrix.copy()
        prediction_matrix_temp = prediction_matrix_temp + zero_matrix
        min_value = np.min(prediction_matrix_temp)

        index_where_2 = np.where(roc_circrna_disease_matrix == 2)
        prediction_matrix_temp[index_where_2] = min_value - 20

        sorted_rna_dis_matrix, sorted_prediction_matrix = sort_matrix(prediction_matrix_temp,
                                                                      roc_circrna_disease_matrix)

        tpr_list = []
        fpr_list = []
        recall_list = []
        precision_list = []
        accuracy_list = []
        F1_list = []
        for cutoff in range(sorted_rna_dis_matrix.shape[0]):
            P_matrix = sorted_rna_dis_matrix[0:cutoff + 1, :]
            N_matrix = sorted_rna_dis_matrix[cutoff + 1:sorted_rna_dis_matrix.shape[0] + 1, :]
            TP = np.sum(P_matrix == 1)
            FP = np.sum(P_matrix == 0)
            TN = np.sum(N_matrix == 0)
            FN = np.sum(N_matrix == 1)
            tpr = TP / (TP + FN)
            fpr = FP / (FP + TN)
            tpr_list.append(tpr)
            fpr_list.append(fpr)
            recall = TP / (TP + FN)
            precision = TP / (TP + FP)
            recall_list.append(recall)
            precision_list.append(precision)
            accuracy = (TN + TP) / (TN + TP + FN + FP)
            F1 = (2 * TP) / (2 * TP + FP + FN)
            F1_list.append(F1)
            accuracy_list.append(accuracy)

        top_list = [10, 20, 50, 100, 200]
        top_results = {}
        for num in top_list:
            P_matrix = sorted_rna_dis_matrix[0:num, :]
            N_matrix = sorted_rna_dis_matrix[num:sorted_rna_dis_matrix.shape[0] + 1, :]
            top_count = np.sum(P_matrix == 1)
            top_results[num] = top_count

        all_tpr.append(tpr_list)
        all_fpr.append(fpr_list)
        all_recall.append(recall_list)
        all_precision.append(precision_list)
        all_accuracy.append(accuracy_list)
        all_F1.append(F1_list)

        fold_auc = np.trapz(tpr_list, fpr_list)

        ckpt_path = os.path.join(out_dir, "best_auc_model.pth")
        torch.save(model.state_dict(), ckpt_path)

        fold_auc_list.append(float(fold_auc))
        fold_aupr_list.append(float(fold_aupr))

        fold_metrics[-1]["AUC"] = float(fold_auc)
        fold_metrics[-1]["AUPR"] = float(fold_aupr)

        print_evaluation_results(count, fold_auc, fold_aupr, top_results)

    print(f"\n{Fore.CYAN}正在计算最终结果...")

    fold_metrics_df = pd.DataFrame(fold_metrics)

    mean_row = fold_metrics_df.drop(columns=["fold"]).mean()
    mean_row["fold"] = "mean"

    mean_row = mean_row[fold_metrics_df.columns]

    fold_metrics_df = pd.concat(
        [fold_metrics_df, pd.DataFrame([mean_row])],
        ignore_index=True
    )

    fold_metrics_df.to_csv("fold_metrics_5fold.csv", index=False)

    tpr_arr = np.array(all_tpr)
    fpr_arr = np.array(all_fpr)
    recall_arr = np.array(all_recall)
    precision_arr = np.array(all_precision)
    accuracy_arr = np.array(all_accuracy)
    F1_arr = np.array(all_F1)

    np.savetxt('tpr_arr_mean_att.csv', tpr_arr, delimiter=',')
    np.savetxt("fpr_arr_mean_att.csv", fpr_arr, delimiter=',')
    np.savetxt('recall_arr_mean_att.csv', recall_arr, delimiter=',')
    np.savetxt("precision_arr_mean_att.csv", precision_arr, delimiter=',')

    mean_cross_tpr = np.mean(tpr_arr, axis=0)
    mean_cross_fpr = np.mean(fpr_arr, axis=0)
    mean_cross_recall = np.mean(recall_arr, axis=0)
    mean_cross_precision = np.mean(precision_arr, axis=0)
    mean_cross_accuracy = np.mean(accuracy_arr, axis=0)

    np.savetxt('mean_cross_tpr_mean_att.csv', mean_cross_tpr, delimiter=',')
    np.savetxt('mean_cross_fpr_mean_att.csv', mean_cross_fpr, delimiter=',')
    np.savetxt('mean_cross_recall_mean_att.csv', mean_cross_recall, delimiter=',')
    np.savetxt('mean_cross_precision_mean_att.csv', mean_cross_precision, delimiter=',')

    mean_accuracy = float(np.mean(fold_acc_list))
    mean_recall   = float(np.mean(fold_rec_list))
    mean_precision= float(np.mean(fold_pre_list))
    mean_F1       = float(np.mean(fold_f1_list))
    mean_MCC = float(np.mean(fold_mcc_list))

    roc_auc = np.trapz(mean_cross_tpr, mean_cross_fpr)

    final_seal_aupr_mean = float(np.mean(fold_aupr_list)) if len(fold_aupr_list) > 0 else 0.0

    mean_metrics = {
        'accuracy': mean_accuracy,
        'recall': mean_recall,
        'precision': mean_precision,
        'f1': mean_F1,
        'mcc': mean_MCC
    }

    print_final_results(mean_metrics, roc_auc, final_seal_aupr_mean)


    if len(all_gate_logs) > 0:
        epochs = all_gate_logs[0]["epoch"].values

        m_overall_mat = np.stack([df["m_overall"].values for df in all_gate_logs], axis=0)
        h_overall_mat = np.stack([df["h_overall"].values for df in all_gate_logs], axis=0)

        m_mean = m_overall_mat.mean(axis=0)
        h_mean = h_overall_mat.mean(axis=0)
        m_std = m_overall_mat.std(axis=0)
        h_std = h_overall_mat.std(axis=0)


        m_global_avg = m_mean.mean()
        h_global_avg = h_mean.mean()

        tail = int(len(epochs) * 0.8)
        m_tail_avg = m_mean[tail:].mean()
        h_tail_avg = h_mean[tail:].mean()

        plt.figure(figsize=(9, 6))
        ax = plt.gca()

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        ax.grid(True, alpha=0.25, linestyle='--')

        ax.plot(
            epochs,
            m_mean,
            lw=2.5,
            label=f"Mamba (gate weight={m_global_avg:.3f})"
        )
        ax.plot(
            epochs,
            h_mean,
            lw=2.5,
            linestyle='--',
            label=f"Hypergraph (gate weight={h_global_avg:.3f})"
        )

        ax.fill_between(epochs, m_mean - m_std, m_mean + m_std, alpha=0.15)
        ax.fill_between(epochs, h_mean - h_std, h_mean + h_std, alpha=0.15)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gate weight (mean across nodes)")
        ax.set_title("Mamba vs Hypergraph Gate Weights (5-fold Mean)")
        ax.set_xlim(1, epochs[-1])
        ax.set_ylim(0.0, 1.0)

        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig("gate_curve_overall_5fold_mean.png", dpi=300)
        plt.close()

    if len(all_gate_logs) > 0:
        epochs = all_gate_logs[0]["epoch"].values

        m_circ_mat = np.stack([df["m_circ"].values for df in all_gate_logs], axis=0)
        h_circ_mat = np.stack([df["h_circ"].values for df in all_gate_logs], axis=0)
        m_dis_mat  = np.stack([df["m_dis"].values  for df in all_gate_logs], axis=0)
        h_dis_mat  = np.stack([df["h_dis"].values  for df in all_gate_logs], axis=0)

        m_circ_mean, m_circ_std = m_circ_mat.mean(axis=0), m_circ_mat.std(axis=0)
        h_circ_mean, h_circ_std = h_circ_mat.mean(axis=0), h_circ_mat.std(axis=0)
        m_dis_mean,  m_dis_std  = m_dis_mat .mean(axis=0), m_dis_mat .std(axis=0)
        h_dis_mean,  h_dis_std  = h_dis_mat .mean(axis=0), h_dis_mat .std(axis=0)

        m_circ_global = m_circ_mean.mean()
        h_circ_global = h_circ_mean.mean()
        m_dis_global  = m_dis_mean.mean()
        h_dis_global  = h_dis_mean.mean()

        plt.figure(figsize=(9, 6))
        ax = plt.gca()

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        ax.grid(True, alpha=0.25, linestyle='--')

        ax.plot(
            epochs, m_circ_mean, lw=2.2,
            label=f"Mamba (circ, gate weight={m_circ_global:.3f})"
        )
        ax.fill_between(epochs, m_circ_mean - m_circ_std, m_circ_mean + m_circ_std,
                        alpha=0.15)

        ax.plot(
            epochs, m_dis_mean, lw=2.2, linestyle='--',
            label=f"Mamba (disease, gate weight={m_dis_global:.3f})"
        )
        ax.fill_between(epochs, m_dis_mean - m_dis_std, m_dis_mean + m_dis_std,
                        alpha=0.15)

        ax.plot(
            epochs, h_circ_mean, lw=2.2,
            label=f"Hypergraph (circ, gate weight={h_circ_global:.3f})"
        )
        ax.fill_between(epochs, h_circ_mean - h_circ_std, h_circ_mean + h_circ_std,
                        alpha=0.15)

        ax.plot(
            epochs, h_dis_mean, lw=2.2, linestyle='--',
            label=f"Hypergraph (disease, gate weight={h_dis_global:.3f})"
        )
        ax.fill_between(epochs, h_dis_mean - h_dis_std, h_dis_mean + h_dis_std,
                        alpha=0.15)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gate weight (mean over nodes)")
        ax.set_title("Gate Weights by Node Type (5-fold Mean)")
        ax.set_xlim(1, epochs[-1])
        ax.set_ylim(0.0, 1.0)

        ax.legend(loc="best")
        plt.tight_layout()
        plt.savefig("gate_curve_groups_5fold_mean.png", dpi=300)
        plt.close()

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
    from matplotlib.ticker import MaxNLocator

    fpr_grid = np.linspace(0.0, 1.0, 1001)
    tpr_interp_list = []
    for i in range(len(all_fpr)):
        fpr_i = np.asarray(all_fpr[i], dtype=float)
        tpr_i = np.asarray(all_tpr[i], dtype=float)
        order = np.argsort(fpr_i)
        fpr_i, tpr_i = fpr_i[order], tpr_i[order]
        uniq_fpr, idx = np.unique(fpr_i, return_index=True)
        tpr_i = tpr_i[idx]
        tpr_interp = np.interp(fpr_grid, uniq_fpr, tpr_i, left=tpr_i[0], right=tpr_i[-1])
        tpr_interp_list.append(tpr_interp)

    tpr_interp_arr = np.vstack(tpr_interp_list) if tpr_interp_list else np.zeros((1, len(fpr_grid)))
    mean_tpr_grid = tpr_interp_arr.mean(axis=0)
    mean_auc_fold = float(np.mean(fold_auc_list))

    fig = plt.figure(figsize=(10, 8))
    ax = plt.gca()

    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.grid(True, alpha=0.25, linestyle='--')

    for i, (fpr_i, tpr_i, auc_i) in enumerate(zip(all_fpr, all_tpr, fold_auc_list), start=1):
        ax.plot(fpr_i, tpr_i, lw=1.5, alpha=0.9, label=f'Fold {i} (AUC = {auc_i:.4f})')

    ax.plot(fpr_grid, mean_tpr_grid, lw=2.5, linestyle='--', label=f'Average (AUC = {mean_auc_fold:.4f})')


    ax.plot([0, 1], [0, 1], linestyle='--', color='k', linewidth=2, alpha=0.7)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    xt = np.linspace(0, 1, 6);
    yt = np.linspace(0, 1, 6)
    ax.set_xticks(xt);
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{t:.1f}" for t in xt])
    ax.set_yticklabels([f"{t:.1f}" for t in yt])
    ax.tick_params(direction='in', length=6, width=1.2)

    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('ROC Curve - All Folds', fontsize=15, fontweight='bold')

    leg = ax.legend(loc='lower right', frameon=True, framealpha=0.9, fontsize=10,
                    bbox_to_anchor=(1.00, 0.03))
    leg.get_frame().set_linewidth(0.8)

    zoom_xmin, zoom_xmax = 0.00, 0.10
    zoom_ymin, zoom_ymax = 0.90, 1.00

    rect = Rectangle((zoom_xmin, zoom_ymin),
                     width=zoom_xmax - zoom_xmin,
                     height=zoom_ymax - zoom_ymin,
                     linewidth=1.2, edgecolor='0.35', facecolor='none', linestyle='-')
    ax.add_patch(rect)

    axins = inset_axes(ax, width="70%", height="70%", loc='upper left',
                       bbox_to_anchor=(0.68, 0.22, 0.30, 0.30),
                       bbox_transform=ax.transAxes, borderpad=0.8)

    for fpr_i, tpr_i in zip(all_fpr, all_tpr):
        axins.plot(fpr_i, tpr_i, lw=1.2, alpha=0.9)
    axins.plot(fpr_grid, mean_tpr_grid, lw=2.0, linestyle='--')

    axins.set_xlim(zoom_xmin, zoom_xmax)
    axins.set_ylim(zoom_ymin, zoom_ymax)
    axins.grid(True, alpha=0.25, linestyle='--')
    axins.xaxis.set_major_locator(MaxNLocator(nbins=4, prune='lower'))
    axins.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='lower'))

    mark_inset(ax, axins, loc1=1, loc2=4, fc="none", ec="0.35", lw=1.0)

    plt.tight_layout()
    plt.savefig('roc_curves_all_folds_closedset_zoom.png', dpi=300, bbox_inches='tight')
    plt.savefig('roc_curves_all_folds_closedset_zoom.svg', bbox_inches='tight')
    plt.close(fig)

    np.savetxt('mean_roc_fpr_grid.csv', fpr_grid, delimiter=',')
    np.savetxt('mean_roc_tpr_grid.csv', mean_tpr_grid, delimiter=',')

    plt.figure(figsize=(6, 6))
    plt.plot(
        fpr_grid,
        mean_tpr_grid,
        linewidth=2.5,
        linestyle='-',
        label=f'Average ROC (AUC = {mean_auc_fold:.4f})'
    )
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)

    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.gca().set_aspect('equal', adjustable='box')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Average ROC Curve (5-fold)')
    plt.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('roc_average_only.png', dpi=300)
    plt.savefig('roc_average_only.svg', dpi=300)
    plt.close()

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    recall_grid = np.linspace(0.0, 1.0, 1001)
    prec_interp_list = []

    for i in range(len(seal_recalls)):
        rec_i = np.asarray(seal_recalls[i], dtype=float)
        pre_i = np.asarray(seal_precisions[i], dtype=float)

        order = np.argsort(rec_i)
        rec_i, pre_i = rec_i[order], pre_i[order]
        uniq_rec, idx = np.unique(rec_i, return_index=True)
        pre_i = pre_i[idx]

        pre_monotone = np.maximum.accumulate(pre_i[::-1])[::-1]

        prec_interp = np.interp(recall_grid, uniq_rec, pre_monotone,
                                left=pre_monotone[0], right=pre_monotone[-1])
        prec_interp_list.append(prec_interp)

    if len(prec_interp_list) > 0:
        prec_interp_arr = np.vstack(prec_interp_list)
        mean_prec_grid = prec_interp_arr.mean(axis=0)
    else:
        mean_prec_grid = np.zeros_like(recall_grid)

    mean_aupr_fold = float(np.mean(fold_aupr_list)) if len(fold_aupr_list) > 0 else float(
        np.trapz(mean_prec_grid, recall_grid))

    fig = plt.figure(figsize=(10, 8))
    ax = plt.gca()
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.grid(True, alpha=0.25, linestyle='--')

    for i, (rec_i, pre_i, aupr_i) in enumerate(zip(seal_recalls, seal_precisions, fold_aupr_list), start=1):
        ax.plot(rec_i, pre_i, lw=1.5, alpha=0.9, label=f'Fold {i} (AUPR = {aupr_i:.4f})')

    ax.plot(recall_grid, mean_prec_grid, lw=2.5, linestyle='--', label=f'Average (AUPR = {mean_aupr_fold:.4f})')

    ax.plot([0, 1], [1, 0], linestyle='--', color='k', linewidth=2, alpha=0.7)

    pad = 0.02
    ax.set_xlim(-pad, 1.02)
    ax.set_ylim(-pad, 1.02)
    xt = np.linspace(0, 1, 6);
    yt = np.linspace(0, 1, 6)
    ax.set_xticks(xt);
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{t:.1f}" for t in xt]);
    ax.set_yticklabels([f"{t:.1f}" for t in yt])
    ax.tick_params(direction='inout', length=6)

    ax.set_xlabel('Recall', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title('PR Curve - All Folds', fontsize=15, fontweight='bold')

    ax.legend(loc='lower left', frameon=True, framealpha=0.9)

    zoom_xmin, zoom_xmax = 0.90, 1.00
    zoom_ymin, zoom_ymax = 0.90, 1.00

    rect = Rectangle((zoom_xmin, zoom_ymin),
                     width=zoom_xmax - zoom_xmin,
                     height=zoom_ymax - zoom_ymin,
                     linewidth=1.2, edgecolor='0.5', facecolor='none', linestyle='-')
    ax.add_patch(rect)

    axins = inset_axes(ax, width="40%", height="40%", loc='upper left',
                       bbox_to_anchor=(0.12, 0.05, 0.5, 0.5),
                       bbox_transform=ax.transAxes, borderpad=0.8)

    for rec_i, pre_i in zip(seal_recalls, seal_precisions):
        axins.plot(rec_i, pre_i, lw=1.2, alpha=0.9)
    axins.plot(recall_grid, mean_prec_grid, lw=2.0, linestyle='--')

    axins.set_xlim(zoom_xmin, zoom_xmax)
    axins.set_ylim(zoom_ymin, zoom_ymax)
    axins.grid(True, alpha=0.25, linestyle='--')
    axins.set_xticks(np.linspace(0.90, 1.00, 6))
    axins.set_yticks(np.linspace(0.90, 1.00, 6))

    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.6", lw=1.0)

    plt.tight_layout()
    plt.savefig('pr_curves_all_folds_closedset_zoom.png', dpi=300, bbox_inches='tight')
    plt.savefig('pr_curves_all_folds_closedset_zoom.svg', bbox_inches='tight')
    plt.close(fig)

    np.savetxt('mean_pr_recall_grid_closedset.csv', recall_grid, delimiter=',')
    np.savetxt('mean_pr_precision_grid_closedset.csv', mean_prec_grid, delimiter=',')

    plt.figure(figsize=(6, 6))
    plt.plot(
        recall_grid,
        mean_prec_grid,
        linewidth=2.5,
        linestyle='-',
        label=f'Average PR (AUPR = {mean_aupr_fold:.4f})'
    )
    plt.plot([0, 1], [1, 0], 'k--', linewidth=1)

    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Average PR Curve (5-fold)')
    plt.legend(loc='lower left')

    plt.tight_layout()
    plt.savefig('pr_average_only.png', dpi=300)
    plt.savefig('pr_average_only.svg', dpi=300)
    plt.close()
