# Сборка приложений, тестов и ручных экспериментов

Запускайте команды из корня проекта. Нужны CMake 3.24 или новее, Ninja
и компилятор C++20. Для `panorama_fisheye` нужен [OpenCV 4.12.0](BUILDING.md#профиль-opencv).
Если CMake не находит пакет, добавьте к команде настройки
`-DOpenCV_DIR=/путь/к/каталогу` с файлом `OpenCVConfig.cmake`.

## Только приложения

```sh
cmake --preset applications
cmake --build --preset applications -j 2
```

В `build/applications/` появятся `panorama_fisheye`, `panorama_view` и другие
команды обработки. Каталоги `tests/`, `experiments/` и `data/` для этого
профиля не нужны. Чтобы собрать приложения без OpenCV, добавьте при настройке
`-DPANORAMA_ENABLE_OPENCV_REFERENCE=OFF`. Просмотрщик останется доступен.

## Автоматические тесты и отдельные инструменты

```sh
cmake --preset release
cmake --build --preset release -j 2
ctest --preset release -N
cmake --build --preset release --target panorama_probe_scene_tracks
cmake --build --preset release --target panorama_experiments -j 2
```

`-N` показывает список зарегистрированных проверок. Для запуска уберите
`-N`. Последние две команды собирают одну ручную пробу и всю группу
соответственно. Выберите нужную команду. Сами эксперименты при сборке
не запускаются. Имена программ, параметры запуска и пути в `build/release/`
сохранены. Аналогично работают `debug`, `asan` и `opencv-4.12.0`.

## Полное воспроизведение

```sh
cmake --preset full
cmake --build --preset full -j 2
ctest --preset full -N
```

В `build/full/` собираются все приложения, тесты и ручные инструменты
с OpenCV. Если сценарий ожидает их в `build/release/`, настройте
`cmake --preset release -DPANORAMA_ENABLE_OPENCV_REFERENCE=ON -DPANORAMA_BUILD_EXPERIMENTS=ON`
и выполните `cmake --build --preset release -j 2`. Значения параметров
сохраняются в кэше каталога. Для независимого сравнения выбирайте разные
каталоги или явно задавайте все три переключателя.

## Как меняется состав сборки

`BUILD_TESTING` включает регистрацию CTest. `PANORAMA_BUILD_EXPERIMENTS`
по умолчанию выключен. При включении он добавляет к обычной сборке
66 ручных программ из [перечня целей](../cmake/Experiments.cmake).
Они доступны по имени и при одном только `BUILD_TESTING=ON`.

Для сравнения взята версия `923d72a` с проверкой `dense_normal.contract`.
В каждой ячейке указаны числа программ и статических библиотек, которые
собираются по умолчанию на macOS с Metal. Параметр OpenCV обозначает
`PANORAMA_ENABLE_OPENCV_REFERENCE`. Служебные цели CMake в подсчёт не входят.

| Тесты | OpenCV | Раньше | Сейчас без экспериментов | Сейчас с экспериментами |
|---|---|---:|---:|---:|
| Нет | Нет | 17 / 31 | 17 / 30 | 83 / 33 |
| Нет | Да | 20 / 38 | 20 / 37 | 86 / 40 |
| Да | Нет | 253 / 37 | 187 / 37 | 253 / 37 |
| Да | Да | 256 / 42 | 190 / 42 | 256 / 42 |

Без тестов библиотека `panorama_response_curve` доступна по имени.
По умолчанию её собирают только потребители из CTest. Ручные инструменты
используют три общие библиотеки `panorama_test_pairs`, `panorama_reference`,
`panorama_test_evidence` и заголовок из `data/series/manifest.json`.
Поэтому их можно собрать без регистрации тестов, но потребуются исходники
из `tests/` и манифест серии.

Без OpenCV команда `panorama_verify_fisheye_render` собирается при включённых
тестах. С OpenCV она входит в приложения вместе с `panorama_fisheye`
и `panorama_probe_fisheye_feature_charts`. Последняя участвует в четырёх
проверках `fisheye_ground`. Для проверки просмотра без OpenCV CTest использует
`panorama_view_cli_fixture`, с OpenCV — настоящий запуск `panorama_fisheye`.

В том же сравнении на данных из репозитория CTest зарегистрировал
836 проверок без OpenCV и 848 с OpenCV. Число и команды проверок сохранились
при обоих значениях `PANORAMA_BUILD_EXPERIMENTS`. На других платформах
и с дополнительными данными список может отличаться.
Например, для регистрации `series_graph.reference.real_series` нужен Graf
в `data/series/local/`. Его проверяющая программа `panorama_verify_series_graph`
входит в тестовую сборку и при отсутствии снимков. После добавления данных
повторите настройку. Отсутствие теста в списке не означает, что он прошёл.

## Потребители исходников

[Приложения](../cmake/Applications.cmake), [обработка пар](../cmake/Pairs.cmake),
[серий](../cmake/Series.cmake), [объектов и Metal](../cmake/Objects.cmake),
[сверхширокоугольных снимков](../cmake/Fisheye.cmake) и
[модули OpenCV](../cmake/OpenCV.cmake) используют [общие библиотеки](../cmake/Core.cmake).
[Контрольные программы](../cmake/tests/) и ручные инструменты дополнительно
используют [эталоны и вспомогательные функции](../cmake/TestSupport.cmake).

В линковке приложений не участвовали 20 исходников из `src/`.
Для тестов и ручных опытов они остались в исходных библиотеках.
В таблице опущены расширение `.cpp` и префикс целей `panorama_`.

| Библиотека | Исходники | Примеры потребителей |
|---|---|---|
| core | spherical_depth_composition, spherical_direction_layer | spherical_depth_tests, probe_scene_depth_surface |
| core | series_direct_pyramid | series_direct_tests, probe_native_refinement |
| core | adaptive_native_refinement, moving_dlt, native_area_raster | probe_bounded_registration, moving_dlt_tests, probe_native_area |
| core | scene_track_extension, scene_bundle_validation, scene_depth_refinement | probe_scene_tracks, scene_depth_tests |
| native_render | native_render, native_seam_repair, native_blend, spatial_radiometry | native_render_tests, native_blend_tests, probe_native_spatial |
| native_render_io | native_render_visualization, native_blend_visualization | probe_native_series, verify_native_blend_controls |
| series_composition, series_composition_io | native_composition_evidence, native_composition_evidence_visualization | render_source_mesh, verify_saved_mesh_composition |
| response_curve | response_curve, series_response_curve, response_holdout | response_curve_tests, series_response_tests |

Для сверки конкретной сборки выполните `ninja -C build/full -t commands`
и `ctest --test-dir build/full --show-only=json-v1` после сборки.
Первая команда показывает компиляцию и линковку, вторая — команды CTest
и их свойства. Для проверки одного инструмента добавьте его имя
после `-t commands`.
