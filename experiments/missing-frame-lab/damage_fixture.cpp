#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs=std::filesystem;
using Json=nlohmann::json;

cv::Mat read(const fs::path& path,int mode=cv::IMREAD_COLOR) {
    const auto result=cv::imread(path.string(),mode | cv::IMREAD_IGNORE_ORIENTATION);
    if (result.empty()) throw std::runtime_error("Cannot read "+path.string());
    return result;
}

void save(const fs::path& path,const cv::Mat& image) {
    if (!cv::imwrite(path.string(),image)) throw std::runtime_error("Cannot write "+path.string());
}

// Coordinates are fractional, fixed before running the estimator, identical on both scenes.
void makeFixture(const fs::path& jpeg,const fs::path& dir,cv::Size size) {
    cv::Mat clean;
    cv::resize(read(jpeg),clean,size,0.,0.,cv::INTER_AREA);
    if (!fs::create_directory(dir)) throw std::runtime_error("Fixture directory already exists");
    fs::create_directory(dir/"truth");
    fs::create_directory(dir/"input");
    save(dir/"truth"/"clean.png",clean);
    const std::array names{"clean","veil","blackout","smear","occlusion","all_dark",
                           "veil_ellipse","blackout_ellipse","smear_ellipse","occlusion_ellipse"};
    for (const std::string_view name:names) {
        cv::Mat damaged=clean.clone(), mask=cv::Mat::zeros(size,CV_8U);
        const cv::Rect box(size.width*11/50,size.height*11/25,size.width/7,size.height/6);
        if (name=="all_dark") {
            mask.setTo(255);
            damaged.setTo(0);
        } else if (name!="clean") {
            if (name.ends_with("_ellipse")) {
                const int y=name.starts_with("blackout")?size.height*73/100:size.height*27/100;
                cv::ellipse(mask,{size.width*24/100,y},{size.width/11,size.height/12},0.,0.,360.,255,cv::FILLED);
            } else {
                mask(box).setTo(255);
            }
            if (name.starts_with("smear")) {
                cv::Mat smeared;
                cv::blur(clean,smeared,{27,3});
                smeared.copyTo(damaged,mask);
            } else {
                const auto color=name.starts_with("veil")?cv::Scalar::all(255):
                    name.starts_with("blackout")?cv::Scalar::all(0):cv::Scalar(93,143,50);
                damaged.setTo(color,mask);
            }
        }
        save(dir/"input"/(std::string(name)+".png"),damaged);
        save(dir/"truth"/(std::string(name)+"-mask.png"),mask);
    }
}

double mae(const cv::Mat& sample,const cv::Mat& clean,const cv::Mat& mask) {
    return cv::norm(sample,clean,cv::NORM_L1,mask)/(3.*std::max(1,cv::countNonZero(mask)));
}

void scoreFixture(const fs::path& fixture,const std::string& name,const fs::path& output) {
    const auto clean=read(fixture/"truth"/"clean.png");
    const auto damaged=read(fixture/"input"/(name+".png"));
    const auto expected=read(fixture/"truth"/(name+"-mask.png"),cv::IMREAD_GRAYSCALE);
    const auto actual=read(output/"repaired.png");
    const auto states=read(output/"state.png",cv::IMREAD_GRAYSCALE);
    const auto owners=read(output/"owners.png",cv::IMREAD_GRAYSCALE);
    const cv::Mat replaced=owners>0;
    if (cv::countNonZero(replaced!=(states==1)) || cv::norm(actual,damaged,cv::NORM_INF,~replaced)>0.)
        throw std::runtime_error("Export changed despite the owner mask");
    const auto trueDamage=cv::countNonZero(expected);
    const auto trueRepair=cv::countNonZero(replaced & expected);
    const Json score{{"damage",trueDamage},
        {"detected_damage",cv::countNonZero((replaced|(states==2)) & expected)},
        {"blur_detected_inside",cv::countNonZero((states==4) & expected)},
        {"appearance_conflict_inside",cv::countNonZero((states==3) & expected)},
        {"replaced_inside",trueRepair},
        {"patch_inside_pct",trueDamage?Json(100.*trueRepair/trueDamage):Json(nullptr)},
        {"replaced_outside",cv::countNonZero(replaced & ~expected)},
        {"outside_max_channel_difference",cv::norm(actual,damaged,cv::NORM_INF,~expected)},
        {"damaged_mae",trueDamage?Json(mae(damaged,clean,expected)):Json(nullptr)},
        {"repaired_mae",trueDamage?Json(mae(actual,clean,expected)):Json(nullptr)}};
    cv::Mat stateMap(actual.size(),CV_8UC3,cv::Scalar(49,44,40));
    stateMap.setTo(cv::Scalar(61,169,94),states==1);
    stateMap.setTo(cv::Scalar(44,150,233),states==2);
    stateMap.setTo(cv::Scalar(136,94,153),states==3);
    stateMap.setTo(cv::Scalar(203,173,66),states==4);
    const std::array names{"WITHHELD ORIGINAL","DAMAGED INPUT","REPAIR OUTPUT","SOURCE / UNCERTAINTY"};
    const std::array images{clean,damaged,actual,stateMap};
    const int width=cvRound(380.*actual.cols/std::max(actual.cols,actual.rows));
    const int height=cvRound(380.*actual.rows/std::max(actual.cols,actual.rows));
    cv::Mat plate(height+45,4*(width+9)+9,CV_8UC3,cv::Scalar(28,24,21));
    for (int i=0;i<4;++i) {
        const int x=9+i*(width+9);
        cv::resize(images[i],plate(cv::Rect(x,36,width,height)),{width,height},0.,0.,cv::INTER_NEAREST);
        cv::putText(plate,names[i],{x,24},cv::FONT_HERSHEY_SIMPLEX,.45,{243,234,225},1,cv::LINE_AA);
    }
    save(output/"comparison.jpg",plate);
    std::ofstream(output/"evaluation.json") << score.dump(2) << '\n';
}

int main(int argc,char** argv) try {
    if (argc==4 && std::string_view(argv[1])=="check-clean") {
        const auto original=read(argv[2]);
        const auto restored=read(fs::path(argv[3])/"repaired.png");
        cv::Mat difference;
        cv::absdiff(original,restored,difference);
        std::vector<cv::Mat> planes;
        cv::split(difference,planes);
        const Json report{{"width",original.cols},{"height",original.rows},
            {"different_pixels",cv::countNonZero(planes[0]|planes[1]|planes[2])},
            {"max_channel_difference",cv::norm(difference,cv::NORM_INF)}};
        std::cout << report.dump() << '\n';
        return 0;
    }
    if (argc==6 && std::string_view(argv[1])=="prepare") {
        makeFixture(argv[2],argv[3],{std::stoi(argv[4]),std::stoi(argv[5])});
        return 0;
    }
    if (argc==5 && std::string_view(argv[1])=="score") {
        scoreFixture(argv[2],argv[3],argv[4]);
        return 0;
    }
    throw std::runtime_error("usage: damage_fixture prepare JPEG NEW_DIR WIDTH HEIGHT | score FIXTURE CASE RESULT");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
