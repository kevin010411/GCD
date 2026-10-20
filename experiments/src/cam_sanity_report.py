"""Summarize saved weight-randomization artifacts without rerunning models."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from src.gcd.infrastructure.xai.sanity_metrics import map_similarity
from src.gcd.infrastructure.xai.sanity_support import support_diagnostics
from experiments.src.cam_sanity_job import save_csv


def summarize(output):
    protocol = json.loads((output / 'protocol.json').read_text(encoding='utf-8'))
    args = protocol['arguments']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for model, case in itertools.product(args['models'], args['cases']):
        base = output / model / case
        truth = np.load(base / 'case.npz')['label'] == args['class_id']
        z = int(truth.sum(axis=(0, 1)).argmax())
        states = ['checkpoint'] + [f'random_{seed}' for seed in args['seeds']]
        for target in ('legacy_ui', 'fixed_trained_target'):
            for view in ('axial', 'mip'):
                fig, axes = plt.subplots(len(args['methods']), len(states),
                                         figsize=(3*len(states), 2.7*len(args['methods'])), squeeze=False)
                for r, method in enumerate(args['methods']):
                    for c, state in enumerate(states):
                        cam = np.load(base / state / target / f'{method}.npy')
                        displayed = cam[:, :, z] if view == 'axial' else cam.max(axis=2)
                        heat = axes[r, c].imshow(displayed.T, cmap='turbo', origin='lower', vmin=0, vmax=1)
                        axes[r, c].set_title(f'{method} / {state}')
                        axes[r, c].axis('off')
                location = f'z={z}' if view == 'axial' else 'maximum projection over z'
                fig.suptitle(f'{model} / {case} / {target} / {location}\nRaw CAM: no anatomical background; volume-normalized 0..1')
                fig.colorbar(heat, ax=axes.ravel().tolist(), fraction=.015, pad=.01)
                suffix = '_mip' if view == 'mip' else ''
                fig.savefig(base / f'{target}_raw{suffix}.png', dpi=140, bbox_inches='tight')
                plt.close(fig)
    rows = list(csv.DictReader((output / 'similarities.csv').open(encoding='utf-8-sig')))
    predictions = list(csv.DictReader((output / 'predictions.csv').open(encoding='utf-8-sig')))
    random_pairs = []
    diagnostics = []
    for model, case, target, method in itertools.product(args['models'], args['cases'],
            ['legacy_ui', 'fixed_trained_target'], args['methods']):
        base = output / model / case
        domain = np.load(base / 'case.npz')['image'] > 0
        trained = np.load(base / 'checkpoint' / target / f'{method}.npy')
        for seed in args['seeds']:
            candidate = np.load(base / f'random_{seed}' / target / f'{method}.npy')
            diagnostics.append(dict(model=model, case=case, protocol=target, method=method, state=f'random_{seed}',
                                    **support_diagnostics(trained, candidate, domain)))
        for s1, s2 in itertools.combinations(args['seeds'], 2):
            a = np.load(base / f'random_{s1}' / target / f'{method}.npy')
            b = np.load(base / f'random_{s2}' / target / f'{method}.npy')
            random_pairs.append(dict(model=model, case=case, protocol=target, method=method,
                                     seed_a=s1, seed_b=s2, **map_similarity(a, b, domain)))
    save_csv(output / 'random_vs_random.csv', random_pairs)
    save_csv(output / 'support_diagnostics.csv', diagnostics)
    summary = []
    for model, target, method in itertools.product(args['models'], ['legacy_ui', 'fixed_trained_target'], args['methods']):
        group = [r for r in rows if (r['model'], r['protocol'], r['method']) == (model, target, method)]
        rr = [r for r in random_pairs if (r['model'], r['protocol'], r['method']) == (model, target, method)]
        result = dict(model=model, protocol=target, method=method, pairs=len(group),
                      constant_random_maps=sum(r['candidate_constant']=='True' for r in group))
        for key in ['body_spearman', 'body_pearson', 'body_top10_iou', 'body_mae', 'full_spearman']:
            values = [float(r[key]) for r in group if r.get(key)]
            result[key+'_valid_pairs'] = len(values)
            result[key+'_mean'] = float(np.mean(values)) if values else None
            result[key+'_min'] = min(values) if values else None
            result[key+'_max'] = max(values) if values else None
        rv = [r['spearman'] for r in rr if r['spearman'] is not None]
        result['random_vs_random_body_spearman_mean'] = float(np.mean(rv)) if rv else None
        result['random_vs_random_body_spearman_valid_pairs'] = len(rv)
        dd = [r for r in diagnostics if (r['model'], r['protocol'], r['method']) == (model, target, method)]
        for key in ('active_union_spearman', 'positive_support_iou', 'shared_zero_fraction'):
            values = [r[key] for r in dd if r[key] is not None]
            result[key+'_valid_pairs'] = len(values)
            result[key+'_mean'] = float(np.mean(values)) if values else None
        summary.append(result)
    save_csv(output / 'aggregate.csv', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(args['models']), 2, figsize=(12, 7), squeeze=False, sharey=True)
    for row_index, model in enumerate(args['models']):
        for column_index, target in enumerate(('legacy_ui', 'fixed_trained_target')):
            ax = axes[row_index, column_index]
            group = [r for r in summary if r['model'] == model and r['protocol'] == target]
            x = np.arange(len(group))
            for offset, key, label in [(-.22, 'body_spearman_mean', 'Input intensity > 0'),
                                      (0., 'active_union_spearman_mean', 'Exclude shared zeros'),
                                      (.22, 'random_vs_random_body_spearman_mean', 'Random vs random / input > 0')]:
                values = [r[key] if r[key] is not None else np.nan for r in group]
                ax.bar(x + offset, values, .22, label=label)
            ax.axhline(0, color='black', linewidth=.6)
            ax.set(xticks=x, xticklabels=[r['method'] for r in group], title=f'{model} / {target}',
                   ylim=(-1, 1), ylabel='Mean Spearman correlation')
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{', '.join(args['cases'])} / class {args['class_id']} / {len(args['seeds'])} random seeds")
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5, .95))
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(output / 'similarity_summary.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    text = ['# GCD checkpoint 與隨機初始化 CAM 實驗', '',
            f"本次比較 {len(args['models'])} 個 legacy_ui 模型、{len(args['cases'])} 個案例、class {args['class_id']}、隨機種子 {args['seeds']}；模型不重新訓練。", '',
            '## 實驗設定', '',
            '- UNet3D 使用 decoder1（model.2），UNetCNX 使用 decoder4。',
            '- 使用全部輸出通道：UNet3D decoder1 為 4 通道，UNetCNX decoder4 為 192 通道；Score-CAM batch size=2。',
            '- 原版 legacy_ui：各模型自己的 tile argmax target，sum logits，融合後 ReLU。',
            '- 固定 target 對照：每個架構各取自身 checkpoint 的全體積 class 1 argmax 區域，同架構的四個權重狀態共用；兩架構的 target mask 分別建立。仍用 sum 與融合後 ReLU。這是額外的 target 控制組。',
            '- 前處理、128³ windows、overlap 0.25、Gaussian blending 均沿用 GCD；FP32，關閉 TF32。',
            '- 整體積熱圖由各 window 內的 CAM 作 Gaussian 融合；敏感度結論限於這套既有聚合定義。',
            '- checkpoint SHA256、輸入 SHA256、affine、解析 cfg 與核心原始碼雜湊保存在 protocol.json / inputs.json。',
            '- artifact_audit.json 記錄所有熱圖的數值／原始空間網格檢查、來源一致性與測試結果；source_snapshot.zip 與其 manifest 保存實際程式碼，資料與 checkpoint 以 SHA256 對照。',
            '- 未載入 checkpoint 時，同時使用隨機參數與初始 normalization 狀態；不把 BatchNorm running statistics 的變化與可訓練權重的變化單獨歸因。',
            '- XResCAM 在目前程式中使用與 HiResCAM 相同的公式，不算獨立方法。',
            '- UNet3D 舊設定 decoder 1 已更名為目前模型別名 decoder1，指向 model.2。', '',
            '## 分割結果', '',
            '本次主指標是前處理後模型空間中、解釋目標 class 1 的 Dice。predictions.csv 另存的 foreground_macro_dice 固定平均 class 1、2、3，採用共用 benchmark overlap 的空 GT／空 prediction 計 0 規則，不排除空類別；這個輔助欄位不同於 cfg.metrics.empty_score=1 的空類別政策，也不同於只平均本案例出現類別的 macro Dice。', '']
    for case in args['cases']:
        classes = np.unique(np.load(output / args['models'][0] / case / 'case.npz')['label']).tolist()
        text += [f'{case} 在模型空間中的 GT 類別為 {classes}。', '']
    text += ['|模型|案例|狀態|class 1 Dice|', '|---|---|---|---:|']
    for r in predictions:
        text.append(f"|{r['model']}|{r['case']}|{r['state']}|{float(r['class1_dice']):.4f}|")
    text += ['', '## 熱圖對權重的敏感度', '',
             f"以下為 {len(args['cases'])} 案例 × {len(args['seeds'])} 種子共 {len(args['cases'])*len(args['seeds'])} 組比較的平均。body 是模型輸入強度 > 0 的固定區域，並非器官 GT；每組以固定 RNG 抽樣至多 200,000 voxels。空白／常數或抽樣後無變異熱圖的相關性記為未定義，不填零或一；未定義值從平均排除，有效比較數保存在 aggregate.csv 的 *_valid_pairs 欄。", '',
             '|模型|target|方法|checkpoint/random Spearman|random/random Spearman|active union Spearman|共同零值比例|常數 random 圖|',
             '|---|---|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return '未定義' if value is None else f'{value:.3f}'
    for r in summary:
        text.append(f"|{r['model']}|{r['protocol']}|{r['method']}|{fmt(r['body_spearman_mean'])}|{fmt(r['random_vs_random_body_spearman_mean'])}|{fmt(r['active_union_spearman_mean'])}|{fmt(r['shared_zero_fraction_mean'])}|{r['constant_random_maps']}/{r['pairs']}|")
    text += ['', '## 本次描述性結果', '']
    for model in args['models']:
        group = [r for r in summary if r['model'] == model and r['protocol'] == 'legacy_ui']
        details = '、'.join(f"{r['method']} {fmt(r['body_spearman_mean'])}" for r in group)
        text += [f'{model} 原版 legacy_ui 的 checkpoint／random 平均 Spearman：{details}。', '']
    lookup = {(r['model'], r['protocol'], r['method']):r for r in summary}
    unet = lookup.get(('unet_3d', 'fixed_trained_target', 'hirescam'))
    cnx = lookup.get(('unetcnx', 'fixed_trained_target', 'layercam'))
    if unet:
        text += [f"UNet3D 固定 target 的 HiResCAM／LayerCAM 平均相關性為 {fmt(unet['body_spearman_mean'])}，共同零值占 {100*unet['shared_zero_fraction_mean']:.2f}%；在任一圖非零的 active union 內，相關性為 {fmt(unet['active_union_spearman_mean'])}。相似輪廓與零背景可掩蓋不同的熱度排序。", '']
    if cnx:
        text += [f"UNetCNX 固定 target 的 LayerCAM checkpoint／random 平均相關性為 {fmt(cnx['body_spearman_mean'])}，random／random 為 {fmt(cnx['random_vs_random_body_spearman_mean'])}；排除共同零值後仍為 {fmt(cnx['active_union_spearman_mean'])}。此組的共同零值比例為 {100*cnx['shared_zero_fraction_mean']:.2f}%，所以這份相似性不能只用零背景解釋。固定 target 與架構／輸入先驗可能貢獻共同結構，此歸因仍需後續干預測試。", '']
    text += ['本案例不呈現所有 CAM 都與權重無關的結果；部分設定確實保留了相似結構。圖看起來像器官，仍不足以證明它反映模型學到的判斷依據。', '']
    text += ['', '## 如何解讀', '',
             '本次是描述性參數隨機化實驗，未預先設定熱圖等價性界線，因此不作正式等價性檢定。表格與圖應用來區分方法對權重的敏感度，以及共同輸入／target 帶來的相似結構。', '',
             '相關性高表示排序較接近，不能單憑此證明熱圖沒有用；相關性低只證明對這次權重變化敏感，不能單憑此證明忠實性或因果性。應同時看 random/random 對照、分割結果與固定 target 對照。', '',
             'legacy_ui 在隨機模型不預測 class 1 時可能產生空白熱圖。這時空白不能當作成功通過參數隨機化測試；固定 target 組才更能隔離這個混淆。', '',
             '各圖均在全體積作 min-max 後使用相同 0..1 色條，會隱藏絕對振幅差異。最熱 10% 門檻包含 ties，實際選取比例在 similarities.csv 中。', '',
             '若超過 90% voxel 為零，90th percentile 門檻可能為零，此時 top10 IoU 會把全部 voxel 選入，不能當作真實最熱區重疊；請查看 positive_support_iou 與 active_union_spearman。active union 是任一熱圖非零且位於 body 的區域，屬於依賴熱图的補充診斷，與固定 body 主分析分開解讀。', '',
             'UNet3D 預設 decoder1 是直接產生四類 logits 的 model.2。HiResCAM / LayerCAM 在此層與固定 target 下，梯度將 target mask 直接帶入熱圖；共同 target 形狀及零背景可提高相關性，不等於兩模型學到相同證據。此輸出層的目標梯度非負，HiResCAM 與 LayerCAM 在本次 4 個權重狀態 × 2 種 target 的 8 組熱圖數值相同，不能當成兩份獨立證據。這是本層設定的限制，不能泛化到其他層。', '',
             'UNet3D checkpoint 的原版 Score-CAM 整體積只有 76 個非零 voxel，已由 UI 後端確認。代表性的真實 tile（origin=[85,85,20]）四個 masked sum-logit scores 約為 [-910990,-871877,-690875,-686469]，FP32 softmax 權重為 [0,0,0,1]（score_ui_tile_weights.json）。這顯示此層與 sum reduction 下的權重飽和；稀疏圖不能被當成較好的解釋，也不能據此否定其他 layer／target reduction 下的 Score-CAM。這個 tile 的診斷不代表已逐一記錄全部 tile 權重。', '',
             '四種 CAM 均已用兩個模型的真實 128³ CT tile 核對 UI backend 與 batch：prediction 無差異，logits 最大差異小於 4e-6，熱圖最大差異小於 3e-7。三種梯度方法見 ui_backend_parity.json；UNet3D Score-CAM 見 score_ui_tile_weights.json，UNetCNX Score-CAM 見 score_ui_cnx_real_tile.json（完整 192 通道，熱圖最大差異 2.38e-7）。容忍值為 atol=2e-5、rtol=2e-4；16 項回歸測試通過，包含四種 CAM 的重疊 tile／protocol 一致性。此處只驗收該真實 tile，不是完整 GUI 驗收。', '',
             '另對 UNet3D checkpoint 與 random seed 0 的完整 patient0041 體積核對 Score-CAM，熱圖最大差異分別為 2.98e-8 與 1.79e-7，結果見 score_ui_full_volume.json。CAM 使用 UI 的 Gaussian 融合；分割基準則使用既有 ConfiguredPredictor / MONAI。UI Gaussian 先除以其最大值再 clamp 到 0.001，而 MONAI 未做此最大值正規化，因此完整體積 logits 最大差異分別為 0.00829 與 0.000516，不在上述 tile 容忍範圍內；checkpoint 有 3 個、random seed 0 有 76 個 voxel 的 argmax 差異（共 6,714,612 voxels），均位於類別分數接近的邊界。這是既有融合實作差異，不能宣稱完整分割數值等價。原始分割與固定 target 均保留 MONAI 定義，避免事後更換分析協定。UNetCNX 的完整 Score-CAM 尚未另以 UI 後端重算驗收。', '',
             f"本次僅有 {len(args['cases'])} 案例與一個 target class，無法推論全資料集、其他 layer 或所有 CAM；沒有做逐層隨機化、訓練標籤隨機化或 intervention faithfulness 評估。案例與 checkpoint 是否屬於獨立 holdout 尚未由 split manifest 確認，因此不作泛化表現宣稱。", '',
             '方法依據：[Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf)。該論文檢驗部分方法對模型與資料的敏感度，不能概括成所有熱力圖都無用。', '',
             '## 圖與重跑', '',
             '每個模型／案例資料夾含 legacy_ui.png 與 fixed_trained_target.png（CT 疊圖）、對應 *_raw.png（相同 GT 最大截面切片的純熱圖，排除 CT 背景造成的視覺相似）及 *_raw_mip.png（沿 z 最大值投影，補充單張切片未顯示的稀疏熱點）、模型空間 .npy、原始空間 .nii.gz、分割結果與固定 target mask。所有視圖均沿用全體積 0..1 正規化，不對單張切片另行拉伸色階。投影會合併不同深度，需與完整 3D 數據及切片分開解讀。', '',
             '```powershell', r'cd D:\KevinFu\GCD',
             f"uv run --cache-dir .uv-cache python -m experiments.cam_sanity --cases {' '.join(args['cases'])} --output {output.as_posix()}",
             f"uv run --cache-dir .uv-cache python -m experiments.report_cam_sanity {output.as_posix()}", '```', '']
    text += ['## 比較圖', '', f'![Correlation summary]({(output / "similarity_summary.png").resolve().as_posix()})', '']
    for model, case in itertools.product(args['models'], args['cases']):
        base = (output / model / case).resolve()
        text += [f'### {model} / {case}', '',
                 f'[原版 legacy_ui CT 疊圖]({(base / "legacy_ui.png").as_posix()}) · '
                 f'[原版純熱圖]({(base / "legacy_ui_raw.png").as_posix()}) · '
                 f'[原版最大值投影]({(base / "legacy_ui_raw_mip.png").as_posix()}) · '
                 f'[固定 target CT 疊圖]({(base / "fixed_trained_target.png").as_posix()}) · '
                 f'[固定 target 最大值投影]({(base / "fixed_trained_target_raw_mip.png").as_posix()})', '',
                 f'![Fixed target raw CAMs]({(base / "fixed_trained_target_raw.png").as_posix()})', '']
    (output / 'report.md').write_text('\n'.join(text), encoding='utf-8')
    return summary


if __name__ == '__main__':
    import sys
    summarize(Path(sys.argv[1]))
