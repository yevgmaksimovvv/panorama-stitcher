    if(feather_overlap && physical_reference.empty() && !selected.residuals.empty())try {
        const auto frozen=read_tone_reference(evidence.selected);
        const auto *pixels=frozen.rgba.get();
        const ColourRasterSamples raw{frozen,samples,area};
        RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)};
        std::vector<double> alpha(area);
        cv::Mat background(int(h),int(w),CV_8U,cv::Scalar(255));
        const int radius=1<<sphere_blend_bands(area);
        for(const auto& edge:selected.residuals)if(!edge.subpixel_witness){
            background.ptr<uchar>()[edge.from]=0;
            background.ptr<uchar>()[edge.to]=0;
        }
        for(std::size_t p=0;p<area;++p){
            alpha[p]=pixels[4*p+3]/255.;
            std::copy_n(pixels+4*p,3,rgb.pixels.data()+3*p);
        }
        const auto read=[&](std::size_t f,std::size_t p){
            if(!frozen.gains[f] || !raw.owner(p))return std::optional<Vector>{};
            return raw.measured(std::uint8_t(f+1),p);
        };
        const auto mix=[&](std::size_t p,cv::Vec3d value,double keep) {
            auto* dst=rgb.pixels.data()+3*p;
            for(int j=0;j<3;++j) {
                const double val=std::lerp(value[j],raw.linear[dst[j]],keep);
                const auto code=std::lround(255*linear_to_srgb(std::clamp(val,0.,1.)));
                if(code>0 && code<255)dst[j]=std::uint8_t(code);
            }
        };
        overlap::propose(background,radius,cameras,read,mix);
        const auto trial=scratch/"overlap-feather.png";
        write_fractional_coverage_png(trial,rgb,alpha);
        constrain_factory_blend_edges(trial,frozen,samples,w,h,true);
        const auto proof=audit_colour_png(trial,frozen,samples,w,h,{},{},{},true);
        const auto source_check=audit_colour_png(trial,seam,samples,w,h,{},{},{},true);
        const auto [checked_now,weak_now]=check_details(trial,frozen);
        const auto [checked_origin,weak_origin]=check_details(trial,seam);
        if(proof.safe && source_check.safe && !weak_now && !weak_origin &&
           proof.conflicts_after<selected.conflicts_after &&
           proof.unmeasured_cross_edges==selected.unmeasured_cross_edges &&
           proof.seam_energy_after+proof.internal_energy_increase<selected.seam_energy_after) {
            const auto resolved=read_tone_reference(trial);
            RgbImage edits{w,h,std::vector<std::uint8_t>(3*area)};
            std::size_t changed=0;
            for(std::size_t p=0;p<area;++p) {
                if(std::equal(pixels+4*p,pixels+4*p+3,resolved.rgba.get()+4*p))continue;
                std::size_t observed=0;
                for(std::size_t f=0;f<cameras;++f)observed+=read(f,p).has_value();
                require(observed>=2 && pixels[4*p+3]==255,"Feather escaped the measured overlap");
                std::fill_n(edits.pixels.data()+3*p,3,255);
                ++changed;
            }
            require(changed==proof.changed_pixels,"Feather mask differs from encoded changes");
            const auto edit_mask=scratch/"overlap-mask.png";
            write_rgb_png(edit_mask,edits);
            std::ofstream record(scratch/"mixed-tone-review.json");
            record<<std::setprecision(17)<<"{\"decision\":\"feather_overlap_verified\",\"before\":"<<selected.conflicts_after
                  <<",\"after\":"<<proof.conflicts_after<<",\"edited_pixels\":"<<changed
                  <<",\"radius\":"<<radius<<",\"checked_details\":"<<checked_now
                  <<",\"checked_original_details\":"<<checked_origin<<",\"weakened_details\":0"
                  <<",\"seam_energy_before\":"<<selected.seam_energy_after
                  <<",\"seam_energy_after\":"<<proof.seam_energy_after
                  <<",\"internal_energy_increase\":"<<proof.internal_energy_increase<<"}\n";
            finish(record);
            std::ofstream ledger(scratch/"mixed-colour-residuals.csv");
            ledger<<std::setprecision(17)<<"from,to,first_source,second_source,excess,clipped_source_mask\n";
            for(const auto& edge:proof.residuals)if(!edge.subpixel_witness)
                ledger<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame
                      <<','<<edge.after<<','<<unsigned(edge.clipped_owner_mask)<<'\n';
            finish(ledger);
            MixedBlendEvidence promoted{trial,base.conflicts_after,proof.conflicts_after,checked_origin,changed};
            promoted.tone_reviewed=true;
            promoted.tone_mask=edit_mask;
            return verify_transfer(promoted,source_check);
        }
    } catch(const cv::Exception& error) {
        std::cerr<<"Overlap resampling retained the prior render: "<<error.what()<<'\n';
    }
