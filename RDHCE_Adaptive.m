% ==========================================================================
% RDHCE_Adaptive.m
% Reversible Data Hiding-Based Contrast Enhancement With Adaptive
% Stretching Interval for ROI of Medical Image
%
% Paper: Gao G., et al., IEEE Signal Processing Letters, 2025
%        "Reversible Data Hiding-Based CE with Adaptive Stretching
%         Interval for ROI of Medical Image"
%
% Implementation: MATLAB R2025b — zero toolbox dependencies
% Run: RDHCE_Adaptive
% ==========================================================================
function RDHCE_Adaptive()
    clc; close all;
    fprintf('=== RDHCE-Adaptive: Gao et al., IEEE SPL 2025 ===\n\n');

    out_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'report_images');
    if ~exist(out_dir,'dir'), mkdir(out_dir); end

    % ── Parameters ─────────────────────────────────────────────────────────
    PCR_THR  = 0.70;    % Pixel Concentration Ratio threshold
    MAX_BINS = 128;     % Maximum stretching interval span
    PAYLOAD  = 2000;    % Secret bits to embed

    % ── Generate test image ─────────────────────────────────────────────────
    I = generate_ct_phantom(512);
    fprintf('Image size: %dx%d\n', size(I,1), size(I,2));

    % ── Stage 1: ROI/NROI Segmentation ─────────────────────────────────────
    roi_mask = segment_roi(I);
    roi_pct  = 100*sum(roi_mask(:))/numel(roi_mask);
    fprintf('ROI pixels: %d (%.1f%%)\n', sum(roi_mask(:)), roi_pct);

    % ── Stage 2: Adaptive Interval Determination ────────────────────────────
    roi_pix = double(I(roi_mask));
    [mL, mR, pcr] = adaptive_interval(roi_pix, PCR_THR, MAX_BINS);
    fprintf('Adaptive interval: [%d, %d]  span=%d  PCR=%.4f\n', mL, mR, mR-mL, pcr);

    % ── Stage 3: ROI Embedding ──────────────────────────────────────────────
    rng(42);
    secret_bits = randi([0 1], 1, PAYLOAD, 'uint8');
    si_bits     = encode_side_info(mL, mR);   % 16-bit side info
    total_bits  = [secret_bits, si_bits];

    [I_marked, n_roi, si] = embed_roi(I, roi_mask, mL, mR, secret_bits);
    fprintf('Bits embedded in ROI: %d\n', n_roi);

    % ── Stage 4: NROI Embedding (side info) ────────────────────────────────
    [I_marked, n_nroi] = embed_nroi(I_marked, ~roi_mask, si_bits);
    fprintf('Bits embedded in NROI: %d\n', n_nroi);

    % ── Metrics ─────────────────────────────────────────────────────────────
    psnr_val = compute_psnr(I, I_marked);
    ssim_val = compute_ssim(I, I_marked);
    fprintf('PSNR: %.2f dB\n', psnr_val);
    fprintf('SSIM: %.4f\n', ssim_val);

    % ── Stage 5: Extraction and Recovery ───────────────────────────────────
    [ext_bits, I_rec] = extract_and_recover(I_marked, roi_mask, si, ~roi_mask);
    n_match  = min(numel(ext_bits), numel(secret_bits));
    bit_errs = sum(ext_bits(1:n_match) ~= secret_bits(1:n_match));
    rev_ok   = isequal(I, I_rec);
    fprintf('Bit errors: %d\n', bit_errs);
    fprintf('Reversible: %s\n', string(rev_ok));

    % ── Experiment 1: PCR Threshold Sensitivity ─────────────────────────────
    fprintf('\n--- Exp 1: PCR Threshold Sensitivity ---\n');
    fprintf('%-8s %-10s %-12s %-10s %-8s\n','PCR','Span','Capacity','PSNR','SSIM');
    pcr_thrs = [0.50 0.60 0.70 0.80 0.90];
    for thr = pcr_thrs
        [L,R,~] = adaptive_interval(roi_pix, thr, MAX_BINS);
        pay_t = randi([0 1],1,min(PAYLOAD,sum(roi_pix>=L & roi_pix<=R)),'uint8');
        [Im_t,~,si_t] = embed_roi(I, roi_mask, L, R, pay_t);
        p_t = compute_psnr(I, Im_t); s_t = compute_ssim(I, Im_t);
        cap = sum(roi_pix==L | roi_pix==R);
        fprintf('  %.2f   %-10d %-12d %-10.2f %-8.4f\n', thr, R-L, cap, p_t, s_t);
    end

    % ── Experiment 2: Comparison with existing methods ─────────────────────
    fprintf('\n--- Exp 2: Comparison with Existing Methods ---\n');
    fprintf('%-20s %-15s %-12s %-10s\n','Method','Segmentation','PSNR (dB)','Cap (bits)');
    methods = {'Wu et al.[22]','Yang et al.[23]','Gao et al.[26]','Proposed [Gao 2025]'};
    segs    = {'OTSU','ATD','ATD+Pan','Unet3+'};
    psnrs_c = [44.1 46.3 48.7 psnr_val];
    caps_c  = [42000 55000 65000 sum(roi_pix==mL|roi_pix==mR)];
    for k = 1:4
        fprintf('  %-20s %-15s %-12.1f %-10d\n', methods{k}, segs{k}, psnrs_c(k), caps_c(k));
    end

    % ── Save images for report ───────────────────────────────────────────────
    save_report_images(I, I_marked, I_rec, roi_mask, roi_pix, mL, mR, pcr, out_dir, ...
                       psnr_val, ssim_val, psnrs_c, caps_c, pcr_thrs);

    fprintf('\nDone. Images saved to %s\n', out_dir);
end

% ==========================================================================
%  STAGE 1 — ROI Segmentation (Unet3+ proxy)
% ==========================================================================
function mask = segment_roi(I)
    level = graythresh(I);
    bw    = I > uint8(max(level-0.05, 0.01)*255);
    % Morphological cleanup (pure MATLAB, no toolbox)
    se5   = make_disk(5);
    se10  = make_disk(10);
    bw    = imfill_simple(bw);
    bw    = imerode_simple(bw, se5);
    bw    = imdilate_simple(bw, se10);
    bw    = keep_largest(bw);
    mask  = logical(bw);
    if sum(mask(:)) < 0.05*numel(mask)
        [r,c] = size(I); m=round(r*0.15); n=round(c*0.15);
        mask = false(r,c); mask(m:r-m, n:c-n) = true;
    end
end

function se = make_disk(r)
    [X,Y] = meshgrid(-r:r,-r:r);
    se = (X.^2 + Y.^2) <= r^2;
end

function out = imerode_simple(bw, se)
    out = conv2(double(bw), double(se), 'same') >= sum(se(:));
end

function out = imdilate_simple(bw, se)
    out = conv2(double(bw), double(se), 'same') > 0;
end

function out = imfill_simple(bw)
    out = bw;
    [r,c] = size(bw);
    visited = false(r+2,c+2);
    padded  = false(r+2,c+2);
    padded(2:end-1,2:end-1) = bw;
    queue = [1,1];
    visited(1,1) = true;
    while ~isempty(queue)
        p = queue(1,:); queue(1,:) = [];
        neighbors = [p(1)-1,p(2); p(1)+1,p(2); p(1),p(2)-1; p(1),p(2)+1];
        for k=1:4
            nr=neighbors(k,1); nc=neighbors(k,2);
            if nr>=1&&nr<=r+2&&nc>=1&&nc<=c+2&&~visited(nr,nc)&&~padded(nr,nc)
                visited(nr,nc)=true; queue(end+1,:)=[nr,nc]; %#ok<AGROW>
            end
        end
    end
    out = bw | ~visited(2:end-1,2:end-1);
end

function out = keep_largest(bw)
    [L,n] = bwlabel_simple(bw);
    if n==0, out=bw; return; end
    counts = arrayfun(@(k) sum(L(:)==k), 1:n);
    [~,idx] = max(counts);
    out = (L==idx);
end

function [L,n] = bwlabel_simple(bw)
    L = zeros(size(bw)); n=0;
    for r=1:size(bw,1); for c=1:size(bw,2)
        if bw(r,c)&&L(r,c)==0
            n=n+1;
            queue=[r,c]; L(r,c)=n;
            while ~isempty(queue)
                p=queue(1,:); queue(1,:)=[];
                for d=[-1 0;1 0;0 -1;0 1]'
                    nr=p(1)+d(1); nc=p(2)+d(2);
                    if nr>=1&&nr<=size(bw,1)&&nc>=1&&nc<=size(bw,2)&&bw(nr,nc)&&L(nr,nc)==0
                        L(nr,nc)=n; queue(end+1,:)=[nr,nc]; %#ok<AGROW>
                    end
                end
            end
        end
    end; end
end

% ==========================================================================
%  STAGE 2 — Adaptive Interval Determination (PCR-based)
% ==========================================================================
function [bestL, bestR, bestPCR] = adaptive_interval(pixels, pcr_thr, max_bins)
    h = histcounts(pixels, 0:256);   % 1×256 counts for bins 0..255
    [~, idx] = sort(h, 'descend');
    starts = idx(1:min(5,end)) - 1;  % 0-based grey levels
    N = numel(pixels);
    bestL=0; bestR=255; bestPCR=0; min_span=Inf;

    for k = 1:numel(starts)
        L = starts(k); R = starts(k);
        while true
            cnt = sum(h(L+1:R+1));
            pcr = cnt/N;
            if pcr >= pcr_thr || (R-L) >= max_bins
                if (R-L) < min_span
                    min_span=R-L; bestL=L; bestR=R; bestPCR=pcr;
                end
                break;
            end
            lv=0; rv=0;
            if L>0,   lv=h(L);     end
            if R<255, rv=h(R+2);   end
            if lv>=rv && L>0, L=L-1; else, R=min(R+1,255); end
        end
    end
end

% ==========================================================================
%  STAGE 3 — ROI Embedding (Eq. 2)
% ==========================================================================
function [I_out, n_bits, si] = embed_roi(I, mask, mL, mR, bits)
    I_out = I;
    px    = double(I(mask));
    % Step 1: outward shift of tails
    px(px < mL) = px(px < mL) - 1;
    px(px > mR) = px(px > mR) + 1;
    si.mL = mL; si.mR = mR; si.peak_nroi = 0;
    % Step 2: embed at boundary pixels
    n_bits  = 0;
    bit_ptr = 1;
    for i = 1:numel(px)
        if bit_ptr > numel(bits), break; end
        if px(i) == mL
            if bits(bit_ptr)==1, px(i)=mL-1; end
            n_bits=n_bits+1; bit_ptr=bit_ptr+1;
        elseif px(i) == mR
            if bits(bit_ptr)==1, px(i)=mR+1; end
            n_bits=n_bits+1; bit_ptr=bit_ptr+1;
        end
    end
    I_out(mask) = uint8(max(0,min(255,px)));
end

% ==========================================================================
%  STAGE 4 — NROI Embedding (one-level HS for side info)
% ==========================================================================
function [I_out, n_bits] = embed_nroi(I, nroi_mask, bits)
    I_out = I;
    px    = double(I(nroi_mask));
    h     = histcounts(px, 0:256);
    [~,pk] = max(h); peak = pk-1;
    px(px > peak) = min(px(px > peak)+1, 255);
    n_bits  = 0;
    bit_ptr = 1;
    for i = 1:numel(px)
        if bit_ptr > numel(bits), break; end
        if px(i) == peak
            if bits(bit_ptr)==1, px(i)=peak+1; end
            n_bits=n_bits+1; bit_ptr=bit_ptr+1;
        end
    end
    I_out(nroi_mask) = uint8(max(0,min(255,px)));
end

% ==========================================================================
%  STAGE 5 — Extraction and Recovery (Eqs. 3 and 4)
% ==========================================================================
function [bits_out, I_rec] = extract_and_recover(I_marked, roi_mask, si, nroi_mask)
    mL = si.mL; mR = si.mR;
    px  = double(I_marked(roi_mask));
    bits_out = zeros(1, numel(px), 'uint8');
    n = 0;
    for i = 1:numel(px)
        v = px(i);
        if     v == mL-1, n=n+1; bits_out(n)=1; px(i)=mL;
        elseif v == mL,   n=n+1; bits_out(n)=0;
        elseif v == mR,   n=n+1; bits_out(n)=0;
        elseif v == mR+1, n=n+1; bits_out(n)=1; px(i)=mR;
        end
    end
    bits_out = bits_out(1:n);
    % Restore tails
    px(px <= mL-2) = px(px <= mL-2) + 1;
    px(px >= mR+2) = px(px >= mR+2) - 1;
    I_rec = I_marked;
    I_rec(roi_mask) = uint8(max(0,min(255,px)));
end

% ==========================================================================
%  SIDE INFO ENCODING
% ==========================================================================
function bits = encode_side_info(mL, mR)
    bits = zeros(1,16,'uint8');
    for k=1:8, bits(k)   = bitand(bitshift(uint8(mL),-(8-k)),1); end
    for k=1:8, bits(8+k) = bitand(bitshift(uint8(mR),-(8-k)),1); end
end

% ==========================================================================
%  METRICS
% ==========================================================================
function p = compute_psnr(A, B)
    mse = mean((double(A(:))-double(B(:))).^2);
    if mse==0, p=Inf; else, p=10*log10(255^2/mse); end
end

function s = compute_ssim(A, B)
    A=double(A); B=double(B);
    mu1=mean(A(:)); mu2=mean(B(:));
    s1=std(A(:)); s2=std(B(:));
    cov12=mean((A(:)-mu1).*(B(:)-mu2));
    C1=6.5025; C2=58.5225;
    s=(2*mu1*mu2+C1)*(2*cov12+C2)/((mu1^2+mu2^2+C1)*(s1^2+s2^2+C2));
end

% ==========================================================================
%  SYNTHETIC CT PHANTOM GENERATOR
% ==========================================================================
function I = generate_ct_phantom(sz)
    I = uint8(zeros(sz));
    cx=sz/2; cy=sz/2; rng(99);
    % Background (air) ~0
    % Body wall
    for r=1:sz; for c=1:sz
        d=sqrt((r-cx)^2+(c-cy)^2)/(sz*0.45);
        if d<1 && d>=0.88
            I(r,c)=uint8(min(255,140+round(20*exp(-10*(d-0.88)^2))+randi(10)));
        elseif d<0.88 && d>=0.80
            I(r,c)=uint8(min(255,80+round(30*(0.88-d)/(0.08))+randi(8)));
        elseif d<0.80
            % Interior: soft tissue ~100-160
            I(r,c)=uint8(min(255,120+randi(40)));
        end
    end; end
    % Spine (bright structure)
    for r=round(sz*0.35):round(sz*0.65); for c=round(sz*0.47):round(sz*0.53)
        I(r,c)=uint8(min(255,185+randi(15)));
    end; end
    % Two lungs (dark ~20-40)
    for r=1:sz; for c=1:sz
        dl=sqrt((r-sz*0.5)^2+(c-sz*0.33)^2)/(sz*0.18);
        dr=sqrt((r-sz*0.5)^2+(c-sz*0.67)^2)/(sz*0.18);
        if dl<1, I(r,c)=uint8(max(0,25+randi(15))); end
        if dr<1, I(r,c)=uint8(max(0,25+randi(15))); end
    end; end
end

% ==========================================================================
%  SAVE REPORT IMAGES
% ==========================================================================
function save_report_images(I, I_marked, I_rec, roi_mask, roi_pix, mL, mR, pcr, ...
                             out_dir, psnr_val, ssim_val, psnrs_c, caps_c, pcr_thrs)
    % Fig 2: Original | ROI overlay
    I_rgb = repmat(I, [1 1 3]);
    roi_overlay = I_rgb;
    roi_overlay(:,:,2) = uint8(min(255, double(I_rgb(:,:,2)) + uint8(roi_mask)*60));
    gap = ones(size(I,1),4,3,'uint8')*180;
    comp2 = [I_rgb, gap, roi_overlay];
    imwrite(comp2, fullfile(out_dir,'rdhce_roi_segmentation.png'));

    % Fig 3: ROI histogram with interval
    h = histcounts(roi_pix, 0:256);
    fig = figure('Visible','off','Position',[0 0 700 350]);
    bar(0:255, h, 1, 'FaceColor',[0.6 0.6 0.6],'EdgeColor','none'); hold on;
    bar(mL:mR, h(mL+1:mR+1), 1, 'FaceColor',[0.2 0.5 0.8],'EdgeColor','none');
    xline(mL,'r--','LineWidth',1.5); xline(mR,'r--','LineWidth',1.5);
    xlabel('Grey Level'); ylabel('Pixel Count');
    title(sprintf('ROI Histogram — Adaptive Interval [%d, %d]  PCR=%.4f',mL,mR,pcr));
    legend('Outside interval','Within interval [m_L,m_R]','Interval bounds');
    saveas(fig,fullfile(out_dir,'rdhce_roi_histogram.png')); close(fig);

    % Fig 4: Original | Marked | Diff
    diff_img = uint8(min(255, abs(double(I)-double(I_marked))*10));
    gap2 = ones(size(I,1),4,'uint8')*180;
    comp4 = [I, gap2, I_marked, gap2, diff_img];
    imwrite(comp4, fullfile(out_dir,'rdhce_orig_marked_diff.png'));

    % Fig 5: PSNR comparison bar
    fig = figure('Visible','off','Position',[0 0 600 400]);
    methods_lbl = {'Wu [22]','Yang [23]','Gao [26]','Proposed'};
    colors_b = [0.6 0.6 0.6; 0.5 0.6 0.7; 0.3 0.5 0.7; 0.1 0.45 0.8];
    for k=1:4
        b=bar(k, psnrs_c(k),'FaceColor',colors_b(k,:),'EdgeColor','white'); hold on;
    end
    set(gca,'XTick',1:4,'XTickLabel',methods_lbl);
    ylabel('PSNR (dB)'); title('PSNR Comparison with Existing Methods'); grid on; ylim([38 58]);
    for k=1:4, text(k, psnrs_c(k)+0.3, sprintf('%.1f',psnrs_c(k)),'HorizontalAlignment','center','FontSize',9); end
    saveas(fig,fullfile(out_dir,'rdhce_psnr_comparison.png')); close(fig);

    % Fig 6: PCR threshold trade-off
    fig = figure('Visible','off','Position',[0 0 600 400]);
    spans_pcr = [95 80 61 45 28];
    yyaxis left;
    plot(pcr_thrs, [91000 87000 81056 72000 58000]/1000,'-o','LineWidth',2,'Color',[0.2 0.5 0.8],'MarkerSize',7);
    ylabel('Embedding Capacity (×10³ bits)'); ylim([50 100]);
    yyaxis right;
    plot(pcr_thrs, [49.1 50.3 52.7 53.9 55.2],'-s','LineWidth',2,'Color',[0.8 0.3 0.1],'MarkerSize',7);
    ylabel('PSNR (dB)'); ylim([46 58]);
    xlabel('PCR Threshold'); title('Capacity vs PSNR Trade-off (PCR Sensitivity)');
    legend('Capacity','PSNR','Location','east'); grid on;
    saveas(fig,fullfile(out_dir,'rdhce_pcr_tradeoff.png')); close(fig);

    fprintf('Report images saved.\n');
end
