# Pocket Resonance

トランペットのマウスピースに装着する、3Dプリント可能な小型共鳴練習器の開発プロジェクト。単に呼気抵抗を加えるのではなく、唇へ戻る周波数依存の圧力フィードバックと、外部への放射音の低減を両立させる。

## 2つの試作設計

現在はいずれも計算・CAD段階で、実物を印刷しての吹奏・音量・衛生・耐久性の検証は未実施。以下の数値は各モデルにおける**計算値**であり、モデル条件が異なるため性能の直接比較には使わない。

| 項目 | A01（ChatGPT） | v0.1 閉管型（Claude） |
|---|---|---|
| 基本構造 | 共通圧力室＋並列3空洞 | らせん状主管＋息抜き管＋消音室 |
| 外形 | φ66 × 約94 mm（MP・金具なし） | φ94 × 163 mm |
| 解析 | 3D有限体積固有モード | 1D伝達行列（粘性・熱損失の近似を含む） |
| 共鳴 | 230.76 / 349.93 / 466.53 Hz | 第2〜8倍音、目標から±21 cent以内 |
| 静音性 | 未計算 | 固定入力音圧の近似モデルで放射音−28〜−62 dB（基準トランペットモデル比。実測ではない） |
| CAD | OpenSCAD、STL 9種 | Python、STL 3種 |

### A01（ChatGPT）

![A01 CAD preview](prototypes/A01/ResonanceTrainer-A01-preview.png)

- [設計・印刷・組立手順](prototypes/A01/README.md)
- [OpenSCAD](prototypes/A01/model.scad)・[STL](prototypes/A01/stl/)
- [3D音響解析コード・結果](prototypes/A01/simulation/)

### v0.1 閉管型（Claude）

![Closed-pipe impedance and SPL simulation](figures/impedance_spl.png)

- [設計メモ・計算結果](docs/design-notes.md)
- [調査記録](docs/research.md)・[印刷・組立ガイド](docs/build-guide-v0.1.md)
- [CAD生成](cad/cad.py)・[STL](cad/stl/)・[1D音響計算](sim/)
- 既存のパスを維持し、A01とは独立した試作として保存。

## 共同開発

- [AGENTS.md](AGENTS.md)：人間・ChatGPT・Claude共通の作業ルール
- [docs/worklog.md](docs/worklog.md)：唯一の共通作業ログ・引き継ぎ（着手前に必ず読む）
- `main`：レビュー済みの設計基準（製品としての実証済みを意味しない）
- `develop`：両AIの設計・比較・改良を共有する開発ブランチ
- Claudeの元の分岐は履歴保存のため保持。通常の新規作業は最新の `develop` から開始する。

[次の開発課題：分岐管型共鳴器・独立レビュー（Issue #1）](https://github.com/physics11688/Pocket-Resonance/issues/1)

Yamaha TROVAの公開資料を参考に、独自の分岐管・空洞型を検討する。

- [Yamaha TROVA 公式発表](https://www.yamaha.com/ja/news_release/2026/26012301/)
- [分岐管の研究資料](https://conforg.fr/cfa2018/cdrom/data/articles/000232.pdf)

## 再現

```sh
python -m pip install -r requirements.txt
# A01
(cd prototypes/A01 && python validate_mesh.py)
(cd prototypes/A01/simulation && python recompute_final.py 1.5 1.0)
# Claude v0.1（リポジトリルートから）
python cad/cad.py
python sim/report_plot.py
```

計算結果を再生成する場合は既存データの差分を確認し、意図しない上書きをコミットしないこと。

公開リポジトリだがライセンスは未決定。
