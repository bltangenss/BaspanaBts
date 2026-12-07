import { displayFx } from "./currency";
import { useState } from "react";
import type { CrossValidationResearch, DeepLearningResearch, ErrorAnalysis, Language } from "./api";

export function DeepResearch({ data, cv, errors, bestEpoch, lang }: { data: DeepLearningResearch; cv?: CrossValidationResearch | null; errors?: ErrorAnalysis | null; bestEpoch: number; lang: Language }) {
  const t = (kk: string, ru: string) => lang === "kk" ? kk : ru;
  const f = (n: number, digits = 2) => Number.isFinite(n) ? n.toLocaleString("ru-RU", { maximumFractionDigits: digits }) : "—";
  const [showRuns, setShowRuns] = useState(false);
  const history = data.training_history;
  const maxLoss = Math.max(...history.flatMap(r => [r.train_mse_standardized_log, r.validation_mse_standardized_log]), 0.001);
  const lastEpoch = Math.max(...history.map(r => r.epoch), 1);
  const x = (epoch: number) => 58 + (epoch - 1) / Math.max(lastEpoch - 1, 1) * 650;
  const y = (loss: number) => 254 - loss / maxLoss * 212;
  const points = (key: "train_mse_standardized_log" | "validation_mse_standardized_log") => history.map(r => `${x(r.epoch)},${y(r[key])}`).join(" ");
  const priceBand = (group: string) => {
    const cuts = errors?.train_price_cuts_kzt || [];
    const index = Number(group);
    if (index === 0) return `< ${f(cuts[0] / (displayFx.kzt_per_usd * 1000))}`;
    if (index === cuts.length) return `≥ ${f(cuts[index-1] / (displayFx.kzt_per_usd * 1000))}`;
    return `${f(cuts[index-1] / (displayFx.kzt_per_usd * 1000))} ≤ y < ${f(cuts[index] / (displayFx.kzt_per_usd * 1000))}`;
  };
  return <section className="deep-research below-section" aria-label={t("Терең оқыту тәжірибесі", "Эксперимент глубокого обучения")}>
    <div className="panel deep-panel">
      <div className="deep-section-heading"><div><div className="eyebrow">FT-Transformer-inspired</div>
        <h2>{t("Нейрондық желінің ішінде", "Внутри нейронной сети")}</h2></div>
        <span className="deep-seed">{t("Таңдалған seed", "Выбранный seed")} · {data.selected_seed}</span></div>
      <p>{t("Сегіз сипаттама үйретілетін векторларға айналады. Attention белгілер арасындағы байланыстарды өңдейді; соңғы қабат логарифмдік бағаны есептейді.", "Восемь характеристик преобразуются в обучаемые векторы. Attention обрабатывает связи между признаками; выходной слой предсказывает логарифмическую цену.")}</p>
      <ol className="deep-architecture">
        <li><strong>5 + 3</strong><span>{t("Сандық және санаттық белгілер", "Числовые и категориальные признаки")}</span></li>
        <li><strong>8 × {data.architecture.d_token}</strong><span>{t("Үйретілетін feature tokens + CLS", "Обучаемые feature tokens + CLS")}</span></li>
        <li><strong>{data.architecture.blocks} × Transformer</strong><span>{data.architecture.heads} heads · LayerNorm · GELU · residual</span></li>
        <li><strong>{t("Баға, ₸", "Цена, ₸")}</strong><span>CLS → LayerNorm → Linear → expm1</span></li>
      </ol>
      <p className="research-note">{t("Бұл — кестелік деректерге бейімделген архитектура. Алдын ала үйретілген тілдік модель қолданылмайды. Attention салмақтары DALE түсіндірмесін немесе себептік әсерді алмастырмайды.", "Архитектура предназначена для таблиц. Предобученная языковая модель не используется. Веса attention не заменяют DALE и не доказывают причинный эффект.")}</p>
    </div>
    <div className="panel deep-panel">
      <h2>{t("Оқыту барысы", "Ход обучения")}</h2>
      <p>{t("Таңдалған модельдің нақты журналынан алынған шығын. Checkpoint тек валидация бойынша таңдалды.", "Фактический журнал выбранной модели. Checkpoint выбран только по валидации.")}</p>
      {history.length ? <>
        <div className="deep-chart" role="img" aria-label={t("Эпохалар бойынша оқыту және валидация шығыны", "Ошибка обучения и валидации по эпохам")}>
          <svg viewBox="0 0 760 300">
            {[0, .25, .5, .75, 1].map(r => <g key={r}><line x1="58" x2="708" y1={y(r * maxLoss)} y2={y(r * maxLoss)} stroke="#e5eaf2"/><text x="48" y={y(r * maxLoss) + 4} textAnchor="end">{f(r * maxLoss)}</text></g>)}
            <polyline points={points("train_mse_standardized_log")} fill="none" stroke="#2563eb" strokeWidth="2.5"/>
            <polyline points={points("validation_mse_standardized_log")} fill="none" stroke="#d97706" strokeWidth="2.5"/>
            <line x1={x(bestEpoch)} x2={x(bestEpoch)} y1="36" y2="254" stroke="#64748b" strokeDasharray="5 4"/>
            <text x="58" y="280">1</text><text x="708" y="280" textAnchor="end">{lastEpoch}</text>
            <text x="380" y="293" textAnchor="middle">{t("Эпоха", "Эпоха")}</text><text x="58" y="20">MSE · standardized log1p</text>
          </svg>
        </div>
        <div className="deep-legend"><span className="train-line">{t("Оқыту", "Обучение")}</span><span className="val-line">{t("Валидация", "Валидация")}</span></div>
        <p className="research-note">{t("Үзік сызық — сақталған checkpoint эпохасы", "Пунктир — эпоха сохранённого checkpoint")}: {bestEpoch}.</p>
        <details><summary>{t("График мәндерін кестемен көру", "Посмотреть значения графика в таблице")}</summary>
          <div className="table-scroll deep-history" tabIndex={0}><table className="comparison-table"><thead><tr><th>{t("Эпоха", "Эпоха")}</th><th>Train MSE</th><th>Validation MSE</th></tr></thead><tbody>{history.map(r => <tr key={r.epoch}><td>{r.epoch}</td><td>{f(r.train_mse_standardized_log, 6)}</td><td>{f(r.validation_mse_standardized_log, 6)}</td></tr>)}</tbody></table></div>
        </details>
      </> : <p>{t("Оқыту журналы жоқ.", "Журнал обучения отсутствует.")}</p>}
    </div>
    <div className="panel deep-panel">
      <h2>{t("Қайталанған тәжірибелер және абляциялар", "Повторные обучения и абляции")}</h2>
      <p>{t("Әр архитектура бірдей дерек бөлінісінде бес рет үйретілді. Орташа мән ± стандарттық ауытқу инициализация мен batch ретінің өзгерісін көрсетеді; бұл cross-validation емес.", "Каждая архитектура обучена пять раз на одном разбиении. Среднее ± стандартное отклонение отражает инициализацию и порядок batch; это не cross-validation.")}</p>
      <div className="table-scroll" role="region" tabIndex={0} aria-label={t("Бес seed нәтижелері", "Результаты пяти seed")}>
        <table className="comparison-table deep-seed-table"><thead><tr><th>{t("Архитектура", "Архитектура")}</th><th>n</th><th>MAE, {t("тыс. USD", "тыс. USD")}</th><th>RMSE, {t("тыс. USD", "тыс. USD")}</th><th>R²</th></tr></thead>
          <tbody>{data.seed_summary.map(row => <tr key={row.family} className={row.family === data.selected_family ? "current-model" : ""}>
            <td>{row.label}</td><td>{row.runs}</td><td>{f(row.mae_mean_kzt/ (displayFx.kzt_per_usd * 1000))} ± {f(row.mae_sd_kzt/ (displayFx.kzt_per_usd * 1000))}</td><td>{f(row.rmse_mean_kzt/ (displayFx.kzt_per_usd * 1000))} ± {f(row.rmse_sd_kzt/ (displayFx.kzt_per_usd * 1000))}</td><td>{f(row.r2_mean, 3)} ± {f(row.r2_sd, 3)}</td>
          </tr>)}</tbody></table>
      </div>
      <p className="research-note">{t("Attention ықпалы mean pooling қолданатын жұппен салыстырылады. 1 және 3 блокты CLS модельдері тереңдікті салыстырады. Параметрлер саны бірдей емес.", "Влияние attention проверяется парой с одинаковым mean pooling. CLS-модели с 1 и 3 блоками сравнивают глубину. Число параметров не уравнивалось.")}</p>
      <button type="button" className="button button-secondary" onClick={() => setShowRuns(!showRuns)} aria-expanded={showRuns}>{t("Тәжірибе шарты", "Условия эксперимента")}</button>
      {showRuns && <div className="deep-protocol"><p>Seed: {data.protocol.seeds.join(", ")}. Dropout: {data.architecture.dropout}.</p>
        <p>{t("Қолданбадағы модель үш блокты CLS тобынан ең аз валидациялық шығын бойынша алынды. Калибрлеу мен тест checkpoint таңдауға қолданылған жоқ.", "Модель приложения выбрана по минимальной валидационной ошибке из группы CLS с тремя блоками. Калибровка и тест не использовались для выбора checkpoint.")}</p>
        {data.protocol.data_split_reused && <p>{t("Бұл тест жиыны бұрынғы курстық нұсқада қаралған. Жаңа тәжірибе бекітілген хаттамамен орындалды, бірақ жаңа соқыр тест деп саналмайды.", "Этот тест уже рассматривался в предыдущей версии работы. Новый эксперимент выполнен по фиксированному протоколу, но не считается новым слепым тестом.")}</p>}
        <p>{t("DALE градиентінің сандық айырмамен ең үлкен салыстырмалы масштабталған қатесі", "Максимальная масштабированная ошибка градиента DALE против численной разности")}: {data.diagnostics.gradient_max_scaled_error.toExponential(2)}.</p>
      </div>}
    </div>
    {cv && <div className="panel deep-panel" aria-label={t("Үш бөлікті топтық тексеру", "Групповая проверка на трёх разбиениях")}>
      <h2>{t("Басқа бөліністерде қалай жұмыс істейді?", "Как меняется качество на других разбиениях?")}</h2>
      <p>{t("Бастапқы оқыту мен валидацияның", "Взяты только исходные обучение и валидация:")} {f(cv.pool_rows, 0)} {t("жазбасы ғана алынды. Үш сыртқы бөлік кезекпен тексеріледі; әрқайсысында жеке ішкі валидация эпоханы таңдайды. Бастапқы calibration мен test бұл тәжірибеге кірмейді.", "записей. Три внешние части по очереди служат проверочными; отдельная внутренняя валидация выбирает эпоху. Исходные calibration и test в этот опыт не входят.")}</p>
      <div className="table-scroll" role="region" tabIndex={0} aria-label={t("Cross-validation нәтижелері", "Результаты cross-validation")}>
        <table className="comparison-table deep-cv-table"><thead><tr><th>{t("Модель", "Модель")}</th><th>{t("Оқыту саны", "Обучений")}</th><th>MAE, тыс. USD</th><th>RMSE, тыс. USD</th><th>R²</th></tr></thead>
          <tbody>{cv.summary.map(row => <tr key={row.family}><td>{row.label}</td><td>{row.runs}</td><td>{f(row.mae_mean_kzt/ (displayFx.kzt_per_usd * 1000))} ± {f(row.mae_sd_kzt/ (displayFx.kzt_per_usd * 1000))}</td><td>{f(row.rmse_mean_kzt/ (displayFx.kzt_per_usd * 1000))} ± {f(row.rmse_sd_kzt/ (displayFx.kzt_per_usd * 1000))}</td><td>{f(row.r2_mean, 3)} ± {f(row.r2_sd, 3)}</td></tr>)}</tbody></table>
      </div>
      <p className="research-note">{t("Әуелі әр сыртқы бөлікте үш seed нәтижесі орташаланды, содан кейін үш бөліктің орташа мәні мен SD есептелді. Бұл сенімділік аралығы емес. Осы сандар қолданбадағы модельді ауыстыруға пайдаланылмады.", "Сначала усреднены три seed внутри каждой внешней части, затем рассчитаны среднее и SD трёх частей. Это не доверительный интервал. Эти результаты не использовались для смены модели приложения.")}</p>
    </div>}
    {errors && <div className="panel deep-panel" aria-label={t("Қателіктің бағаға тәуелділігі", "Ошибки по ценовым группам")}>
      <h2>{t("Жалпы көрсеткіштің артында не бар?", "Что скрывает средний результат?")}</h2>
      <p>{t("Тест хабарландырулары нақты ұсыныс бағасы бойынша топтастырылды. Шекаралар оқыту бағаларының квартильдерінен алынды. Қымбат пәтерлердегі қате мен қамту жалпы орташа мәннен өзгеше болуы мүмкін.", "Тестовые объявления сгруппированы по фактической цене предложения. Границы взяты из квартилей обучающих цен. Ошибка и покрытие дорогих квартир могут заметно отличаться от общего среднего.")}</p>
      <div className="table-scroll" role="region" tabIndex={0} aria-label={t("Баға топтары бойынша өлшемдер", "Метрики ценовых групп")}>
        <table className="comparison-table deep-error-table"><thead><tr><th>{t("Ұсыныс бағасы, мың USD", "Цена предложения, тыс. USD")}</th><th>n</th><th>MAE, тыс. USD</th><th>{t("Аралықтың қамтуы", "Покрытие интервала")}</th></tr></thead>
          <tbody>{errors.groups.train_price_quartile.map(row => <tr key={row.group}><td>{priceBand(row.group)}</td><td>{row.n}</td><td>{f(row.mae_kzt / (displayFx.kzt_per_usd * 1000))}</td><td>{f(row.coverage * 100)}%</td></tr>)}</tbody></table>
      </div>
      <p className="research-note">{t("Бұл — модель таңдалғаннан кейінгі сипаттамалық талдау. Номинал 80% барлық баға тобына бірдей кепілдік бермейді. Топтар жаңа пәтерді бағалау кезінде қолданылмайды: оның нақты бағасы алдын ала белгісіз.", "Это описательный анализ после выбора модели. Номинальные 80% не гарантируются отдельно каждой ценовой группе. Эти группы не применяются при оценке новой квартиры: её фактическая цена заранее неизвестна.")}</p>
    </div>}
  </section>;
}
