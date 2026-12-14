// Optional diagnostics for one measured sphere and its separately bound layers.
import '@material/web/button/filled-tonal-button.js';
import '@material/web/button/text-button.js';
import '@material/web/dialog/dialog.js';

const integer = new Intl.NumberFormat('ru-RU');
const percent = new Intl.NumberFormat('ru-RU', {minimumFractionDigits: 2, maximumFractionDigits: 2});
const number = x => Number.isFinite(x) ? integer.format(x) : 'Нет замера';
const share = x => Number.isFinite(x) ? percent.format(x) + '%' : 'Неизвестно';

export function setupReview(info, reset) {
  if (!info) return;
  const dialog = document.getElementById('review');
  if (!dialog) return;
  document.body.classList.add('review-mode');
  const facts = document.getElementById('review-facts');
  const state = document.getElementById('coverage');
  const status = info.ambiguous ? 'Спорная геометрия' : info.refused ? 'Неполная сфера' :
    info.missing ? 'Есть дорисовка' : 'Без пропусков';
  const up = info.upVerified ? 'Проверена' : info.upEstimated ? 'Оценка по камерам' : 'Не подтверждена';
  state.textContent = status + ' · ' + share(info.percent);
  const fields = [
    ['Развёртка', info.width + ' × ' + info.height],
    ['Привязано ракурсов', number(info.located) + ' из ' + number(info.total)],
    ...(Number.isInteger(info.pairs) ? [['Проверенные связи камер', number(info.pairs)]] : []),
    ...(Number.isInteger(info.distinct) ? [['Совпадения без повторов', number(info.distinct) + ' (−' + number(info.repeats) + ')']] : []),
    [info.ambiguous ? 'Растр с неподтверждённой геометрией' : 'Покрытие исходниками', share(info.percent)],
    ['Вне проекций', number(info.gaps) + ' пикс.'],
    ['Неясная видимость', number(info.uncertain) + ' пикс.'],
    info.paint ? ['Дорисовано в полной гипотезе', number(info.paint) + ' пикс.'] :
      info.partial ? ['Частичная гипотеза', number(info.partial) + ' пикс.'] :
        ['Полная дорисовка', 'Нет'],
    ['Смещения на швах', number(info.displaced)],
    ['Непроверенные переходы', number(info.unchecked)],
    ['Цветовые конфликты', number(info.colours)],
    ['Вертикаль', up],
    ['Чистый пол', info.floor ? 'Подтверждён' : 'Не подтверждён'],
  ];
  for (const [label, value] of fields) {
    const term = document.createElement('dt'), def = document.createElement('dd');
    term.textContent = label;
    def.textContent = value;
    facts.append(term, def);
  }
  document.getElementById('reason').textContent = info.reason;
  let summary = 'Покрытие измерено по площади сферы. Дорисовка в него не входит.';
  const d = info.direction;
  if (d && !info.ambiguous) {
    const arc = (a,b) => Math.round(a) + '°…' + Math.round(b) + '°';
    const yaw = d.yaw_span_deg === 360 ? 'весь круг' : 'азимут ' + arc(d.yaw_from_deg,d.yaw_to_deg) +
      (d.yaw_interval_crosses_antimeridian ? ' через ±180°' : '');
    summary += ' Проверьте по JPEG: ' + yaw + ', высота ' + arc(d.pitch_from_deg,d.pitch_to_deg) +
      ' в координатах развёртки.';
  }
  document.getElementById('review-intro').textContent = summary;
  document.getElementById('open-review').addEventListener('click', () => dialog.show());
  document.getElementById('close-review').addEventListener('click', () => dialog.close());
  const recenter = document.getElementById('recenter');
  recenter.addEventListener('click', reset);
  recenter.textContent = info.missing ? 'К пропуску' : 'Исходный вид';
}
