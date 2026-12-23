# Методички к защите проекта «Панорамы»

В каждой методичке можно проследить один участок работы от входных фотографий до проверки результата. На примерах разобраны обозначения, расчёты и строки программы. Схемы показывают общий принцип склейки и отдельные операции каждого участника.

**[Скачать методички вместе с курсовой, 285 страниц](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/Panorama-Reader.pdf)** · [Только шесть методичек, 85 страниц](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/Panorama-Guides.pdf)

## По участникам

- [Максимов Е. Д.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/01-Maksimov.pdf) · 15 страниц. Перенос точки между кадрами, расчёт площади сферы и построение вида на экране.
- [Викулов Д. Г.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/02-Vikulov.pdf) · 14 страниц. Чтение снимков, поиск совпадений в обе стороны, запись результата и показ панорамы.
- [Итальев Д. М.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/03-Italyev.pdf) · 15 страниц. Выделение углов, сравнение деталей и измерение смещения на швах.
- [Козина М. А.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/04-Kozina.pdf) · 14 страниц. Калибровка объектива, положение камер и оценка направления пропущенного снимка.
- [Колчин А. О.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/05-Kolchin.pdf) · 13 страниц. Измерение резкости, выравнивание яркости и смешивание цветов.
- [Ситдиков И. Р.](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/guides/06-Sitdikov.pdf) · 14 страниц. Выбор шва, замена штатива фотографией пола и восстановление повреждённых участков.

## Переходы по документам

В версии с курсовой нажмите на номер страницы рядом с пояснением. Откроется соответствующее место в отчёте. Внизу каждой страницы отчёта есть фамилии для возврата к методичкам. Первые 85 страниц относятся к методичкам, далее сохранена собственная нумерация курсовой от 1 до 200.

Для переходов из отдельной методички скачайте [групповой отчёт](https://raw.githubusercontent.com/yevgmaksimovvv/panorama-stitcher/main/docs/report/Panorama-Group.pdf) под именем `Panorama-Group.pdf` в ту же папку. Если программа просмотра не поддерживает переходы между файлами, используйте версию с курсовой.

Имена файлов над фрагментами кода ведут на конкретные строки в GitHub. Основная программа показана по [редакции 971a522](https://github.com/yevgmaksimovvv/panorama-stitcher/tree/971a52222016130504b95225f19ee2873aea619b), эксперименты с потерей кадров — по [редакции 4445d84](https://github.com/yevgmaksimovvv/panorama-stitcher/tree/4445d84a193ffdaca7d347d1e2199a63b351609d/experiments/missing-frame-lab).

Обоснование методов подбора преобразования для пола приведено в работах авторов [USAC](https://rahulraguram.com/projects/2_project/) и [MAGSAC](https://openaccess.thecvf.com/content_CVPR_2019/papers/Barath_MAGSAC_Marginalizing_Sample_Consensus_CVPR_2019_paper.pdf).
