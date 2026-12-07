# Data: BuzzFeedNews/figure-skating-scores (ISU 공식 채점표를 CSV로 바꾼 자료)
#         https://github.com/BuzzFeedNews/figure-skating-scores
# 실행 방법: 아래 DATA_DIR에 데이터 폴더 경로를 적고 python analysis.py
# 결과: figures 폴더에 그래프, results.txt에 숫자

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# 데이터 폴더 경로. 자기 컴퓨터 경로로 바꿔서 실행
DATA_DIR = "C:/Users/lsmco/OneDrive - 홍천여자고등학교/문서/전산물리학/figure-skating-scores-master/figure-skating-scores-master/data/tidy"
N_REPEAT = 2000          # 부트스트랩, 순열 검정 반복 횟수
np.random.seed(2026)     # 매번 같은 결과가 나오도록 난수 고정

# Claude에게 "그래프에서 한글이 깨지지 않게 하는 방법"을 물어봄
# 윈도우는 Malgun Gothic, 맥은 AppleGothic, 리눅스는 Noto Sans CJK KR 글꼴을 차례로 시도함
from matplotlib import font_manager
installed = [f.name for f in font_manager.fontManager.ttflist]
for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"]:
    if font in installed:
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False
os.makedirs("figures", exist_ok=True)

results = []


def report(text):
    print(text)
    results.append(text)


# =====================================================================
# 1. 데이터 불러오기
# =====================================================================
# Claude에게 "performances.csv에서 시니어 경기만 남기고 종목, 쇼트/프리 열을 만드는 코드"를 요청함
p = pd.read_csv(DATA_DIR + "/performances.csv")
p = p[~p["program"].str.startswith("JUNIOR")].reset_index(drop=True)

discipline = []
for prog in p["program"]:
    if prog.startswith("ICE DANCE"):
        discipline.append("ICE DANCE")
    elif prog.startswith("PAIRS"):
        discipline.append("PAIRS")
    elif prog.startswith("LADIES"):
        discipline.append("LADIES")
    else:
        discipline.append("MEN")
p["discipline"] = discipline
p["segment"] = np.where(p["program"].str.contains("SHORT"), "SHORT", "FREE")
p["skater"] = p["name"] + " | " + p["discipline"]       # 선수(팀) 이름 + 종목
p["fall_day"] = p["total_deductions"] >= 1               # 감점 1점 이상 = 넘어진 날

# Claude에게 "17개 대회를 열린 날짜 순서대로 번호 매겨 줘"라고 요청함 (ISU 대회 일정 기준)
comp_order = {
    "ISU GP 2016 Progressive Skate America": 1,
    "ISU GP 2016 Skate Canada International": 2,
    "ISU GP Rostelecom Cup 2016": 3,
    "ISU GP Trophee de France 2016": 4,
    "ISU GP Audi Cup of China 2016": 5,
    "ISU GP NHK Trophy 2016": 6,
    "ISU Grand Prix of Figure Skating Final 2016": 7,
    "ISU European Figure Skating Championships 2017": 8,
    "ISU Four Continents Championships 2017": 9,
    "ISU World Figure Skating Championships 2017": 10,
    "ISU GP Rostelecom Cup 2017": 11,
    "ISU GP 2017 Skate Canada International": 12,
    "ISU GP Audi Cup of China 2017": 13,
    "ISU GP NHK Trophy 2017": 14,
    "ISU GP Internationaux de France de Patinage 2017": 15,
    "ISU GP 2017 Bridgestone Skate America": 16,
    "Grand Prix Final 2017 Senior and Junior": 17,
}
p["comp_order"] = p["competition"].map(comp_order)

# 대회 안 순위를 0~1로 바꿈 (1 = 1등, 0 = 꼴찌)
p["rank_pct"] = 0.0
for (comp, prog), sub in p.groupby(["competition", "program"]):
    n = sub["rank"].max()
    p.loc[sub.index, "rank_pct"] = 1 - (sub["rank"] - 1) / (n - 1)

# Claude에게 "쇼트와 프리, 남자와 여자는 점수 크기가 다른데 한 번에 비교하려면?"이라고 물어봄
# 답변: 종목×구간 묶음마다 (값 - 평균) / 표준편차 로 표준화(z-score)함
for col, new in [("total_element_score", "tes_z"), ("total_component_score", "pcs_z")]:
    p[new] = 0.0
    for (d, s), sub in p.groupby(["discipline", "segment"]):
        p.loc[sub.index, new] = (sub[col] - sub[col].mean()) / sub[col].std()

report(f"시니어 경기 {len(p)}개, 선수(팀) {p['skater'].nunique()}명, 대회 {p['competition'].nunique()}개")

GROUPS = [(d, s) for d in ["MEN", "LADIES", "PAIRS", "ICE DANCE"] for s in ["SHORT", "FREE"]]
KOREAN = {"MEN": "남자 싱글", "LADIES": "여자 싱글", "PAIRS": "페어", "ICE DANCE": "아이스댄스",
          "SHORT": "쇼트", "FREE": "프리"}


# =====================================================================
# 분석 1. TES와 PCS는 별개인가 (선행 연구 재현)
# =====================================================================
# Claude에게 "종목×구간마다 TES와 PCS의 상관계수를 구하고 산점도 8개를 그려 줘"라고 요청함
report("\n[분석 1] TES와 PCS의 상관계수 (종목×구간)")
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
r_list = []
for i, (d, s) in enumerate(GROUPS):
    sub = p[(p["discipline"] == d) & (p["segment"] == s)]
    r = np.corrcoef(sub["total_element_score"], sub["total_component_score"])[0, 1]
    r_list.append(r)
    report(f"  {KOREAN[d]} {KOREAN[s]}: 경기 {len(sub)}개, r = {r:.3f}")
    ax = axes[i % 2, i // 2]
    ax.scatter(sub["total_element_score"], sub["total_component_score"], s=9, alpha=0.55, color="#2b6cb0")
    ax.set_title(f"{KOREAN[d]} {KOREAN[s]}  r = {r:.2f}")
    ax.set_xlabel("TES (기술 점수)")
    ax.set_ylabel("PCS (예술 점수)")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig1_tes_pcs_scatter.png", dpi=150)
plt.close(fig)
report(f"  평균 r = {np.mean(r_list):.3f}, 최소 {np.min(r_list):.3f}, 최대 {np.max(r_list):.3f}")


# =====================================================================
# 분석 2. TES로 설명되지 않는 PCS(보너스)는 이름값을 따라가는가
# =====================================================================
# Claude에게 "종목×구간마다 PCS를 TES로 직선 피팅하고, 남은 잔차를 'PCS 보너스'로 저장해 줘"라고 요청함
# 6주차 fitting 실습에서 쓴 np.polyfit을 그대로 씀 (1 = 직선, 2 = 2차식)
p["pcs_bonus"] = 0.0
p["pcs_bonus2"] = 0.0      # 2차식으로 피팅한 잔차 (강건성 확인용)
for d, s in GROUPS:
    sub = p[(p["discipline"] == d) & (p["segment"] == s)]
    line = np.polyfit(sub["tes_z"], sub["pcs_z"], 1)
    curve = np.polyfit(sub["tes_z"], sub["pcs_z"], 2)
    p.loc[sub.index, "pcs_bonus"] = sub["pcs_z"] - np.polyval(line, sub["tes_z"])
    p.loc[sub.index, "pcs_bonus2"] = sub["pcs_z"] - np.polyval(curve, sub["tes_z"])

# Claude에게 "각 경기마다 그 선수가 '이전 대회들'에서 받은 평균 순위, 평균 PCS 보너스,
# 평균 TES를 계산해 줘. 같은 대회나 이후 대회 정보가 섞이면 안 됨"이라고 요청함
p["prior_rank"] = np.nan
p["prior_bonus"] = np.nan
p["prior_tes"] = np.nan
p["n_prior"] = 0
for i in range(len(p)):
    same_skater = p["skater"] == p.loc[i, "skater"]
    before = p["comp_order"] < p.loc[i, "comp_order"]
    prev = p[same_skater & before]
    if len(prev) > 0:
        p.loc[i, "prior_rank"] = prev["rank_pct"].mean()
        p.loc[i, "prior_bonus"] = prev["pcs_bonus"].mean()
        p.loc[i, "prior_tes"] = prev["tes_z"].mean()
        p.loc[i, "n_prior"] = len(prev)

d2 = p.dropna(subset=["prior_rank"]).reset_index(drop=True)
report(f"\n[분석 2] 이전 대회 기록이 있는 경기 {len(d2)}개, 선수(팀) {d2['skater'].nunique()}명")


# Claude에게 "같은 선수의 경기들은 서로 독립이 아닌데 신뢰구간을 어떻게 구하나"를 물어봄
# 답변: 선수를 단위로 복원추출(부트스트랩)해서 같은 계산을 여러 번 반복하고, 결과의 2.5%와 97.5% 값을 95% 신뢰구간으로 씀
def split_by_skater(df):
    # 선수 이름 -> 그 선수의 경기들 (매번 찾지 않도록 미리 나눠 둠)
    return {sk: sub for sk, sub in df.groupby("skater")}


def resample_skaters(by_skater):
    skaters = list(by_skater.keys())
    picked = np.random.choice(len(skaters), size=len(skaters), replace=True)
    return pd.concat([by_skater[skaters[j]] for j in picked])


def regression_coef(df, x_cols, y_col):
    model = LinearRegression().fit(df[x_cols], df[y_col])
    return model.coef_


def bootstrap_coef(df, x_cols, y_col):
    # 선형회귀 계수의 95% 신뢰구간
    by_skater = split_by_skater(df)
    coefs = []
    for k in range(N_REPEAT):
        coefs.append(regression_coef(resample_skaters(by_skater), x_cols, y_col))
    coefs = np.array(coefs)
    return np.percentile(coefs, 2.5, axis=0), np.percentile(coefs, 97.5, axis=0)


# Claude에게 "'원래 예술성이 좋은 선수'와 '이기던 선수'를 구분하려면 어떤 변수를 함께 넣어야 하나"를 물어봄
# 답변: 이전 대회 PCS 보너스(평소 예술성)를 함께 넣으면, 이전 순위 계수는 예술성과 별개인 '이름값'에 가까워짐
X = ["prior_bonus", "prior_rank"]
coef = regression_coef(d2, X, "pcs_bonus")
low, high = bootstrap_coef(d2, X, "pcs_bonus")
report("  오늘 PCS 보너스 = a × 이전 PCS 보너스 + b × 이전 순위 + c")
report(f"    이전 보너스 계수 a = {coef[0]:.3f} (95% CI {low[0]:.3f} ~ {high[0]:.3f})")
report(f"    이전 순위  계수 b = {coef[1]:.3f} (95% CI {low[1]:.3f} ~ {high[1]:.3f})")

# 순열 검정: 이전 순위를 무작위로 섞으면 이름값과 보너스의 관계가 끊김.
# 섞은 데이터에서 실제만큼 큰 계수가 나오는 비율이 p값
# Claude에게 "부트스트랩 말고 순열 검정으로도 확인하는 코드"를 요청함
count = 0
for k in range(N_REPEAT):
    shuffled = d2.copy()
    shuffled["prior_rank"] = np.random.permutation(shuffled["prior_rank"].values)
    if abs(regression_coef(shuffled, X, "pcs_bonus")[1]) >= abs(coef[1]):
        count += 1
p_value = (count + 1) / (N_REPEAT + 1)
report(f"    순열 검정 p = {p_value:.4f} ({N_REPEAT}회)")

# 강건성 확인 1: 직선 대신 2차식으로 피팅한 잔차를 써도 같은가
# Claude에게 "TES와 PCS 관계가 직선이 아니면 결과가 달라질 수 있는데 어떻게 확인하나"를 물어봄
coef2 = regression_coef(d2, X, "pcs_bonus2")
low2, high2 = bootstrap_coef(d2, X, "pcs_bonus2")
report(f"    [확인] 2차식 잔차: 이전 순위 계수 {coef2[1]:.3f} (95% CI {low2[1]:.3f} ~ {high2[1]:.3f})")

# 강건성 확인 2: 이름값을 이전 순위 대신 이전 대회 평균 TES로 정의해도 같은가
X3 = ["prior_bonus", "prior_tes"]
coef3 = regression_coef(d2, X3, "pcs_bonus")
low3, high3 = bootstrap_coef(d2, X3, "pcs_bonus")
report(f"    [확인] 이전 평균 TES: 계수 {coef3[1]:.3f} (95% CI {low3[1]:.3f} ~ {high3[1]:.3f})")

# 그림 2: 이전 순위를 5구간으로 나눠 구간별 평균 PCS 보너스
# 오차 막대는 평균 ± 1.96 × 표준오차 (표준오차 = 표준편차 / √개수)
labels = ["하위 20%", "20~40%", "40~60%", "60~80%", "상위 20%"]
d2["bin"] = pd.qcut(d2["prior_rank"], 5, labels=labels)   # 개수가 같도록 5구간으로 나눔
means, errors = [], []
for b in labels:
    values = d2[d2["bin"] == b]["pcs_bonus"]
    means.append(values.mean())
    errors.append(1.96 * values.std() / np.sqrt(len(values)))
report("  구간별 평균 보너스: " + ", ".join(f"{b} {m:+.2f}" for b, m in zip(labels, means)))

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(range(5), means, yerr=errors, capsize=4, color="#2b6cb0", alpha=0.85)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(5))
ax.set_xticklabels(labels)
ax.set_xlabel("이전 대회들의 평균 순위 (이름값)")
ax.set_ylabel("PCS 보너스 (TES로 설명 안 되는 PCS, 표준편차 단위)")
ax.set_title("같은 TES라도 이전에 잘했던 선수가 PCS를 더 받는다")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig2_reputation_bonus.png", dpi=150)
plt.close(fig)


# =====================================================================
# 분석 3. 같은 선수가 실수한 날, PCS는 TES만큼 떨어지는가
# =====================================================================
# Claude에게 "선수마다 자기 평균보다 TES와 PCS가 얼마나 달라졌는지(dTES, dPCS)를 구하고,
# 상위권 선수와 나머지 선수의 기울기를 비교하는 코드"를 요청함
keep = []
for (sk, s), sub in p.groupby(["skater", "segment"]):
    if len(sub) >= 3:                  # 같은 구간에 3경기 이상 나온 선수만
        keep.append(sub)
c = pd.concat(keep)
c["dT"] = 0.0
c["dP"] = 0.0
mean_tes, mean_pcs = [], []
for (sk, s), sub in c.groupby(["skater", "segment"]):
    c.loc[sub.index, "dT"] = sub["tes_z"] - sub["tes_z"].mean()
    c.loc[sub.index, "dP"] = sub["pcs_z"] - sub["pcs_z"].mean()
    mean_tes.append(sub["tes_z"].mean())
    mean_pcs.append(sub["pcs_z"].mean())

# 상위권: 이 분석에 들어간 선수 중 평균 순위가 상위 25%
skater_rank = c.groupby("skater")["rank_pct"].mean()
cut = skater_rank.quantile(0.75)
top_skaters = skater_rank[skater_rank >= cut].index
c["top"] = c["skater"].isin(top_skaters)
report(f"\n[분석 3] 같은 구간 3경기 이상 선수만: 경기 {len(c)}개, 선수 {c['skater'].nunique()}명 (상위권 {len(top_skaters)}명)")

# Claude에게 "TES-PCS 상관을 '선수 사이 차이'와 '같은 선수 안 경기별 차이'로 나눠 보는 방법"을 물어봄
r_between = np.corrcoef(mean_tes, mean_pcs)[0, 1]
r_within = np.corrcoef(c["dT"], c["dP"])[0, 1]
slope_all = np.polyfit(c["dT"], c["dP"], 1)[0]
share_skater = (c["pcs_z"] - c["dP"]).var() / c["pcs_z"].var()      # PCS 분산 중 선수 평균의 몫
share_today = r_within ** 2 * c["dP"].var() / c["pcs_z"].var()      # 같은 선수 안에서 그날 TES가 더 설명하는 몫
report(f"  선수 사이 상관 r = {r_between:.3f}, 같은 선수 안 상관 r = {r_within:.3f}, 같은 선수 안 기울기 {slope_all:.3f}")
report(f"  PCS 분산 중 선수 평균으로 설명되는 몫 {share_skater:.3f}, 그날 TES로 더 설명되는 몫 {share_today:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
axes[0].scatter(mean_tes, mean_pcs, s=18, alpha=0.6, color="#2b6cb0")
axes[0].set_title(f"선수 사이: 평균 TES vs 평균 PCS  r = {r_between:.2f}")
axes[0].set_xlabel("선수별 평균 TES (표준편차)")
axes[0].set_ylabel("선수별 평균 PCS (표준편차)")
axes[1].scatter(c["dT"], c["dP"], s=10, alpha=0.45, color="#c05621")
axes[1].set_title(f"같은 선수 안: 그날 TES 변화 vs PCS 변화  r = {r_within:.2f}")
axes[1].set_xlabel("자기 평균 대비 TES 변화 (표준편차)")
axes[1].set_ylabel("자기 평균 대비 PCS 변화 (표준편차)")
for ax in axes:
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.plot([-3, 3], [-3, 3], "k--", lw=0.8, alpha=0.5)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig4_between_within.png", dpi=150)
plt.close(fig)

# 상위권과 나머지의 기울기 (TES가 1 떨어질 때 PCS가 얼마나 떨어지나)
top = c[c["top"]]
rest = c[~c["top"]]
slope_top = np.polyfit(top["dT"], top["dP"], 1)[0]
slope_rest = np.polyfit(rest["dT"], rest["dP"], 1)[0]

# 기울기 차이의 95% 신뢰구간 (선수 단위 부트스트랩)
diffs = []
c_by_skater = split_by_skater(c)
for k in range(N_REPEAT):
    sample = resample_skaters(c_by_skater)
    a = sample[sample["top"]]
    b = sample[~sample["top"]]
    diffs.append(np.polyfit(a["dT"], a["dP"], 1)[0] - np.polyfit(b["dT"], b["dP"], 1)[0])
report(f"  기울기: 상위권 {slope_top:.3f}, 나머지 {slope_rest:.3f}, "
       f"차이 {slope_top - slope_rest:.3f} (95% CI {np.percentile(diffs, 2.5):.3f} ~ {np.percentile(diffs, 97.5):.3f})")

# 넘어진 날(감점 1점 이상) 자기 평균 대비 TES, PCS 변화
fall_tes, fall_pcs, fall_n = [], [], []
for name, group in [("상위권", top), ("나머지", rest)]:
    fall = group[group["fall_day"]]
    fall_tes.append(fall["dT"].mean())
    fall_pcs.append(fall["dP"].mean())
    fall_n.append(len(fall))
    report(f"  {name} 넘어진 날 {len(fall)}경기: TES {fall['dT'].mean():+.3f}, PCS {fall['dP'].mean():+.3f}, "
           f"PCS 하락 / TES 하락 = {fall['dP'].mean() / fall['dT'].mean():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for name, group, color, slope in [("나머지", rest, "#718096", slope_rest), ("상위권", top, "#c53030", slope_top)]:
    axes[0].scatter(group["dT"], group["dP"], s=10, alpha=0.45, color=color, label=f"{name} (기울기 {slope:.2f})")
    xs = np.linspace(-2.5, 1.5, 10)
    axes[0].plot(xs, np.polyval(np.polyfit(group["dT"], group["dP"], 1), xs), color=color, lw=2.5)
axes[0].axhline(0, color="k", lw=0.6)
axes[0].axvline(0, color="k", lw=0.6)
axes[0].set_xlabel("자기 평균 대비 TES 변화 (표준편차)")
axes[0].set_ylabel("자기 평균 대비 PCS 변화 (표준편차)")
axes[0].set_title("기술이 무너진 날, 예술 점수는 얼마나 따라 떨어지나")
axes[0].legend()
axes[0].grid(alpha=0.3)

x = np.arange(2)
axes[1].bar(x - 0.18, fall_tes, 0.36, label="TES 변화", color="#a0aec0")
axes[1].bar(x + 0.18, fall_pcs, 0.36, label="PCS 변화", color="#c53030")
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"상위권\n(넘어진 {fall_n[0]}경기)", f"나머지\n(넘어진 {fall_n[1]}경기)"])
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel("자기 평균 대비 변화 (표준편차)")
axes[1].set_title("넘어진 날의 점수 변화")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig3_bad_day.png", dpi=150)
plt.close(fig)


# =====================================================================
# 분석 4. 수업에서 배운 머신러닝 모델로 다음 시즌 PCS 예측
# =====================================================================
# Claude에게 "2016-17 시즌으로 학습하고 2017-18 시즌 PCS를 예측해서, TES만 쓴 모델과
# 이름값 변수까지 쓴 모델을 선형회귀, Ridge, LASSO, 결정 트리, k-NN으로 비교하는 코드"를 요청함
d4 = d2.copy()
d4["is_free"] = (d4["segment"] == "FREE").astype(int)
d4["fall"] = d4["fall_day"].astype(int)
d4["ladies"] = (d4["discipline"] == "LADIES").astype(int)
d4["pairs"] = (d4["discipline"] == "PAIRS").astype(int)
d4["dance"] = (d4["discipline"] == "ICE DANCE").astype(int)
base_cols = ["tes_z", "fall", "is_free", "ladies", "pairs", "dance"]
name_cols = ["prior_rank", "prior_bonus", "prior_tes", "n_prior"]

train = d4[d4["comp_order"] <= 10]    # 2016-17 시즌
test = d4[d4["comp_order"] >= 11]     # 2017-18 시즌
report(f"\n[분석 4] 학습: 2016-17 시즌 {len(train)}경기, 시험: 2017-18 시즌 {len(test)}경기")

# Ridge, LASSO, k-NN은 변수 크기에 영향을 받아서 StandardScaler로 크기를 맞춘 뒤 학습함
# Claude에게 "LASSO의 alpha는 얼마로 하나"를 물어봄 -> 교차검증으로 고르면 0.01 근처라서 0.01로 고정
models = {
    "선형회귀": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "LASSO": Lasso(alpha=0.01),
    "결정 트리": DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0),
    "k-NN (k=15)": KNeighborsRegressor(n_neighbors=15),
}
r2_table = {"TES만": [], "TES+이름값": []}
for feature_name, cols in [("TES만", base_cols), ("TES+이름값", base_cols + name_cols)]:
    scaler = StandardScaler().fit(train[cols])
    X_train = scaler.transform(train[cols])
    X_test = scaler.transform(test[cols])
    for model_name, model in models.items():
        model.fit(X_train, train["pcs_z"])
        r2 = r2_score(test["pcs_z"], model.predict(X_test))
        r2_table[feature_name].append(r2)
        report(f"  {model_name:10s} {feature_name:8s} 시험 R2 = {r2:.3f}")

# LASSO 계수와 결정 트리 변수 중요도 (TES+이름값 모델 기준, 마지막으로 학습한 것)
lasso = models["LASSO"]
tree = models["결정 트리"]
report("  LASSO 계수: " + ", ".join(f"{col} {w:+.3f}" for col, w in zip(base_cols + name_cols, lasso.coef_)))
report("  결정 트리 중요도: " + ", ".join(f"{col} {w:.3f}" for col, w in zip(base_cols + name_cols, tree.feature_importances_) if w > 0))

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(models))
ax.bar(x - 0.2, r2_table["TES만"], 0.4, label="TES만", color="#a0aec0")
ax.bar(x + 0.2, r2_table["TES+이름값"], 0.4, label="TES + 이름값 변수", color="#c53030")
for i in range(len(models)):
    ax.text(i - 0.2, r2_table["TES만"][i] + 0.01, f"{r2_table['TES만'][i]:.2f}", ha="center")
    ax.text(i + 0.2, r2_table["TES+이름값"][i] + 0.01, f"{r2_table['TES+이름값'][i]:.2f}", ha="center")
ax.set_xticks(x)
ax.set_xticklabels(list(models))
ax.set_ylabel("2017-18 시즌 PCS 예측 R² (시험 데이터)")
ax.set_ylim(0, 1)
ax.set_title("이름값 변수를 넣으면 다음 시즌 PCS를 더 잘 맞힌다")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("figures/fig5_ml_models.png", dpi=150)
plt.close(fig)

# 결과 저장
with open("results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(results) + "\n")