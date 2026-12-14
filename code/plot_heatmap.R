# Support recovery, prediction, and cross-setting performance in one figure.
text_color <- function(values, palette) {
  colors <- rep('#D9D9D9',length(values)); valid <- is.finite(values)
  rgb <- grDevices::colorRamp(unlist(palette),space='Lab')(values[valid])
  colors[valid] <- grDevices::rgb(rgb[,1],rgb[,2],rgb[,3],maxColorValue=255)
  channels <- t(grDevices::col2rgb(colors))/255
  linear <- ifelse(channels<=.04045,channels/12.92,((channels+.055)/1.055)^2.4)
  luminance <- as.vector(linear %*% c(.2126,.7152,.0722))
  ifelse((luminance+.05)/.05 >= 1.05/(luminance+.05),'black','white')
}

prepare_composite <- function(folder,cfg,allow_partial=FALSE) {
  summary <- utils::read.csv(file.path(folder,'summary.csv'),stringsAsFactors=FALSE)
  status <- utils::read.csv(file.path(folder,'status.csv'),stringsAsFactors=FALSE)
  methods <- unname(unlist(cfg$methods$order)); style <- cfg$plot$publication_style
  status <- status[status$method %in% methods,]
  phase <- unique(status$phase)
  if(length(phase)!=1 || !phase %in% c('formal','smoke')) stop('Expected one simulation phase')
  planned <- if(phase=='smoke') 1 else cfg$design$replicates
  conditions <- expand.grid(rho=unlist(cfg$design$rho),bayes_r=unlist(cfg$design$bayes_risk),case_id=names(cfg$design$cases),stringsAsFactors=FALSE)
  conditions$n_train <- vapply(conditions$case_id,function(c) if(phase=='smoke') cfg$design$smoke$n_train else cfg$design$cases[[c]]$n_train,numeric(1))
  conditions$s <- vapply(conditions$case_id,function(c) cfg$design$cases[[c]]$s,numeric(1))
  conditions$scenario <- sprintf('%s_rho%03d_risk%03d',conditions$case_id,round(100*conditions$rho),round(100*conditions$bayes_r))
  cells <- conditions[rep(seq_len(nrow(conditions)),each=length(methods)),]
  cells$method <- rep(methods,nrow(conditions)); cells$series <- 'literature_meier'
  cells$truth_unit <- 'model_term'; cells$readout <- 'selection'; cells$metric <- 'support_f1'
  key <- function(d) paste(d$scenario,d$method,sep='|')
  selected <- summary[summary$metric=='support_f1' & summary$readout=='selection' & summary$method %in% methods,]
  if(anyDuplicated(key(selected)) || anyDuplicated(paste(key(status),status$replicate))) stop('Duplicate condition/method keys')
  matched <- match(key(cells),key(selected)); cells$summary_present <- !is.na(matched)
  for(column in c('mean','n','sd','ci_low','ci_high')) cells[[column]] <- selected[[column]][matched]
  cells$planned <- planned
  cells$selection_completed <- vapply(key(cells),function(k) sum(key(status)==k & status$selection_status=='completed'),integer(1))
  cells$status_rows <- vapply(key(cells),function(k) sum(key(status)==k),integer(1))
  for(column in c('status','selection_status')) cells[[column]] <- vapply(key(cells),function(k) paste(sort(unique(status[[column]][key(status)==k])),collapse=';'),character(1))
  if(any(cells$n!=cells$selection_completed,na.rm=TRUE) || any(!is.na(cells$mean) & (!is.finite(cells$mean) | cells$mean<0 | cells$mean>1))) stop('Invalid F1 means or replicate counts')
  full <- phase=='formal' && all(!is.na(cells$n) & cells$n==planned)
  if(!full && !allow_partial) stop('Complete formal results required; use --allow-partial for preliminary plots')
  cells$cell_state <- ifelse(!cells$summary_present,'missing',ifelse(cells$n==0,'no_valid_replicates',ifelse(cells$n<planned,'partial_replicates','complete')))
  cells$display_text <- ifelse(is.finite(cells$mean),sprintf('%.2f',cells$mean),'NA')
  cells$n_label <- if(full) '' else ifelse(cells$n>0,paste0('n=',cells$n),'')
  cells$method_label <- unname(unlist(cfg$methods$labels)[cells$method])
  means <- vapply(methods,function(m) mean(cells$mean[cells$method==m],na.rm=TRUE),numeric(1))
  methods <- methods[order(-means,seq_along(methods),na.last=TRUE)]
  cells <- cells[order(match(cells$scenario,conditions$scenario),match(cells$method,methods)),]
  cells$x <- match(cells$rho,unlist(cfg$design$rho))+(match(cells$bayes_r,unlist(cfg$design$bayes_risk))-1)*(3+style$risk_gap)
  position <- match(cells$method,methods); highlighted <- match(cfg$plot$highlight_method,methods)
  # Isolate the highlighted row even when a preliminary run ranks it below first place.
  cells$y <- length(methods)+1-position-style$group_gap_rows*(position>highlighted)
  if(highlighted>1) cells$y <- cells$y-style$group_gap_rows*(position>=highlighted)
  cells$is_col_max <- is.finite(cells$mean) & abs(cells$mean-ave(cells$mean,cells$scenario,FUN=function(x) if(any(is.finite(x))) max(x,na.rm=TRUE) else NA_real_))<=1e-12
  cells$text_color <- text_color(cells$mean,cfg$plot$palette)
  setting <- stats::aggregate(mean~case_id+method,data=cells,FUN=mean)
  names(setting)[3] <- 'mean_f1'
  setting <- setting[order(match(setting$case_id,names(cfg$design$cases)),match(setting$method,methods)),]
  setting$method_label <- unname(unlist(cfg$methods$labels)[setting$method])
  setting$y <- cells$y[match(setting$method,cells$method)]; setting$x <- 7+style$risk_gap+style$mean_col_gap
  setting$is_setting_max <- abs(setting$mean_f1-ave(setting$mean_f1,setting$case_id,FUN=max))<=1e-12
  setting$display_text <- sprintf('%.2f',setting$mean_f1); setting$text_color <- text_color(setting$mean_f1,cfg$plot$palette)
  lr <- summary[summary$metric=='auroc' & summary$readout=='lr' & summary$method %in% methods,]
  if(anyDuplicated(key(lr)) || (full && (nrow(lr)!=216 || any(lr$n!=planned) || any(!is.finite(lr$mean))))) stop('Incomplete LR AUROC results')
  reference <- function(method,readout) {
    d <- summary[summary$metric=='auroc' & summary$method==method & summary$readout==readout & summary$n>0,]
    if(!nrow(d) || (full && (nrow(d)!=24 || any(d$n!=planned)))) stop('Missing reference AUROC: ',method)
    mean(d$mean)
  }
  overall <- data.frame(method=methods,method_label=unname(unlist(cfg$methods$labels)[methods]),stringsAsFactors=FALSE)
  ranks <- ave(cells$mean,cells$scenario,FUN=function(x) rank(-x,ties.method='average',na.last='keep'))
  overall$overall_f1 <- vapply(methods,function(m) mean(cells$mean[cells$method==m],na.rm=TRUE),numeric(1))
  overall$min_setting_f1 <- vapply(methods,function(m) min(setting$mean_f1[setting$method==m]),numeric(1))
  overall$max_setting_f1 <- vapply(methods,function(m) max(setting$mean_f1[setting$method==m]),numeric(1))
  overall$f1_range <- overall$max_setting_f1-overall$min_setting_f1
  overall$mean_rank <- vapply(methods,function(m) mean(ranks[cells$method==m],na.rm=TRUE),numeric(1))
  overall$overall_lr_auroc <- vapply(methods,function(m) mean(lr$mean[lr$method==m & lr$n>0],na.rm=TRUE),numeric(1))
  dominance <- outer(seq_along(methods),seq_along(methods),Vectorize(function(i,j)
    overall$overall_f1[i]>=overall$overall_f1[j] && overall$overall_lr_auroc[i]>=overall$overall_lr_auroc[j] &&
    (overall$overall_f1[i]>overall$overall_f1[j] || overall$overall_lr_auroc[i]>overall$overall_lr_auroc[j])))
  overall$n_dominated <- rowSums(dominance); overall$n_dominated_by <- colSums(dominance); overall$is_pareto <- overall$n_dominated_by==0
  overall$oracle_benchmark_auroc <- reference('oracle_prob','oracle_prob'); overall$all_features_lr_auroc <- reference('all_features','lr')
  list(cells=cells,setting_means=setting,overall_tradeoff_summary=overall,methods=methods,full=full)
}


composite_plot <- function(prepared,cfg) {
  style <- cfg$publication_style; fs <- style$role_font_sizes; font <- cfg$style$font_family
  gap <- style$risk_gap; xm <- 7+gap+style$mean_col_gap
  x_right <- xm+.5+.14; x_left <- c(-5.6,-.35)
  colors <- unlist(style$method_colors); methods <- prepared$methods; highlight <- cfg$highlight_method
  panels <- lapply(unlist(cfg$case_order),function(case) {
    d <- prepared$cells[prepared$cells$case_id==case,]; left <- case %in% c('A','C'); top <- max(d$y)+.5
    labels <- d[!duplicated(d$method),]; if(!left) labels <- labels[FALSE,,drop=FALSE]
    m <- prepared$setting_means[prepared$setting_means$case_id==case,]
    tile <- rbind(data.frame(x=d$x,y=d$y,value=d$mean,text=d$display_text,text_color=d$text_color,bold=FALSE),
      data.frame(x=m$x,y=m$y,value=m$mean_f1,text=m$display_text,text_color=m$text_color,bold=m$is_setting_max))
    risks <- data.frame(x=c(2,5+gap),label=vapply(unlist(cfg$risk_order),function(v)
      paste(deparse(bquote(italic('r') * ' = ' * .(sprintf('%.2f',v)))),collapse=''),character(1)))
    rhos <- data.frame(x=c(1:3,1:3+3+gap),label=rep(format(unlist(cfg$rho_order),trim=TRUE),2))
    desc <- c(A='sparse',B='dense',C='dense',D='distributed')[[case]]
    title1 <- paste(deparse(bquote(bold(.(paste(tolower(case),'Setting',case))))),collapse='')
    title2 <- paste(deparse(bquote(bold(.(paste0('(',desc,', '))*bolditalic('n')*.(paste0(' = ',d$n_train[1],', '))*
      bolditalic('s')*.(paste0(' = ',d$s[1],')'))))),collapse='')
    p <- ggplot2::ggplot(tile,ggplot2::aes(x=x,y=y,fill=value))+
      ggplot2::geom_tile(width=1,height=1,color='white',linewidth=style$tile_border_linewidth)+
      ggplot2::geom_text(data=labels,inherit.aes=FALSE,ggplot2::aes(x=-.05,y=y,label=method_label,
        fontface=ifelse(method==highlight,'bold','plain')),hjust=1,family=font,size=fs$method_label/ggplot2::.pt)+
      ggplot2::geom_text(ggplot2::aes(label=text,color=text_color,fontface=ifelse(bold,'bold','plain')),
        family=font,size=fs$heatmap_cell/ggplot2::.pt)+
      ggplot2::geom_text(data=risks,inherit.aes=FALSE,ggplot2::aes(x=x,y=top+1.60,label=label),parse=TRUE,family=font,size=fs$axis_title/ggplot2::.pt)+
      ggplot2::geom_text(data=rhos,inherit.aes=FALSE,ggplot2::aes(x=x,y=top+.60,label=label),family=font,size=fs$axis_title/ggplot2::.pt)+
      ggplot2::annotate('text',x=if(left) -.10 else .18,y=top+.60,label='ρ',hjust=1,fontface='italic',family=font,size=fs$axis_title/ggplot2::.pt)+
      ggplot2::annotate('text',x=xm,y=top+1.10,label='Mean',family=font,size=fs$axis_title/ggplot2::.pt)+
      ggplot2::annotate('segment',x=6.5+gap+style$mean_col_gap/2,xend=6.5+gap+style$mean_col_gap/2,
        y=min(d$y)-.5,yend=top+.2,color='#BDBDBD',linewidth=.3)+
      ggplot2::annotate('segment',x=c(.5,3.5+gap),xend=c(3.5,6.5+gap),y=top+1.10,yend=top+1.10,color='#BDBDBD',linewidth=.3)+
      ggplot2::annotate('text',x=.5,y=top+4.05,label=title1,hjust=0,parse=TRUE,family=font,size=fs$panel_title/ggplot2::.pt)+
      ggplot2::annotate('text',x=.5,y=top+2.80,label=title2,hjust=0,parse=TRUE,family=font,size=fs$panel_title/ggplot2::.pt)+
      ggplot2::scale_fill_gradientn(colors=unlist(cfg$palette),limits=c(0,1),breaks=seq(0,1,.25),name=style$colorbar_title)+
      ggplot2::guides(fill=ggplot2::guide_colorbar(title.position='top',title.hjust=.5,frame.colour='#666666',
        frame.linewidth=.35,ticks.colour='#333333',ticks.linewidth=.35,
        barwidth=grid::unit(style$colorbar_width_cm,'cm'),barheight=grid::unit(style$colorbar_height_cm,'cm')))+
      ggplot2::scale_color_identity()+
      ggplot2::coord_cartesian(xlim=c(x_left[if(left) 1 else 2],x_right),ylim=c(min(d$y)-.65,top+4.6),expand=FALSE)+
      ggplot2::theme_void(base_family=font,base_size=cfg$style$font_size)+
      ggplot2::theme(plot.margin=ggplot2::margin(5,6,3,6),legend.position='bottom',legend.direction='horizontal',
        legend.title=ggplot2::element_text(size=fs$axis_title),legend.text=ggplot2::element_text(size=fs$axis_text))
    highlight_y <- d$y[match(highlight,d$method)]
    if(style$highlight_grasp_row) p <- p+ggplot2::annotate('rect',xmin=c(.5,3.5+gap,xm-.5),xmax=c(3.5,6.5+gap,xm+.5),
      ymin=highlight_y-.5,ymax=highlight_y+.5,fill=NA,color='#084081',linewidth=.65)
    p
  })
  overall <- prepared$overall_tradeoff_summary
  overall$y <- prepared$cells$y[match(overall$method,prepared$cells$method)]
  overall$face <- ifelse(overall$method==highlight,'bold','plain')
  overall$color <- unname(colors[overall$method])
  grasp <- overall[overall$method==highlight,]
  base_theme <- ggplot2::theme_classic(base_family=font,base_size=cfg$style$font_size)+
    ggplot2::theme(axis.title=ggplot2::element_text(size=fs$axis_title),axis.text=ggplot2::element_text(size=fs$axis_text),
      plot.title=ggplot2::element_text(size=fs$panel_title,hjust=0,margin=ggplot2::margin(b=8)),
      plot.margin=ggplot2::margin(10,8,6,6),axis.line=ggplot2::element_line(linewidth=.3),axis.ticks=ggplot2::element_line(linewidth=.3))
  xr <- c(.42,.78); yr <- c(.750,.822)
  if(!prepared$full) {
    xr <- range(c(xr,overall$overall_f1),na.rm=TRUE) + c(-.04,.04)
    yr <- range(c(yr,overall$overall_lr_auroc,overall$all_features_lr_auroc),na.rm=TRUE) + c(-.06,.02)
  }
  dx <- diff(xr); dy <- diff(yr)
  label_x <- if(prepared$full) c(.425,.775) else xr+c(.025,-.025)*dx
  label_y <- if(prepared$full) c(.756,.814) else yr+c(.12,-.12)*dy
  oracle_x <- label_x[2]; oracle_y <- yr[2]-.002/.072*dy
  reference_x <- xr[1]+.28/.36*dx; reference_y <- yr[1]+.004/.072*dy
  e <- ggplot2::ggplot(overall,ggplot2::aes(x=overall_f1,y=overall_lr_auroc))+
    ggplot2::geom_hline(yintercept=overall$all_features_lr_auroc[1],color='#AAAAAA',linetype='dashed',linewidth=.3)+
    ggplot2::annotate('segment',x=xr[1],xend=grasp$overall_f1,y=grasp$overall_lr_auroc,yend=grasp$overall_lr_auroc,color='#7BCCC4',linetype='dashed',linewidth=.3)+
    ggplot2::annotate('segment',x=grasp$overall_f1,xend=grasp$overall_f1,y=yr[1],yend=grasp$overall_lr_auroc,color='#7BCCC4',linetype='dashed',linewidth=.3)+
    ggplot2::geom_point(ggplot2::aes(fill=method,shape=method,size=method),color='white',stroke=.5)+
    ggplot2::scale_fill_manual(values=colors,guide='none')+
    ggplot2::scale_shape_manual(values=setNames(ifelse(methods==highlight,23,21),methods),guide='none')+
    ggplot2::scale_size_manual(values=setNames(ifelse(methods==highlight,3.8,2.7),methods),guide='none')+
    ggrepel::geom_text_repel(ggplot2::aes(label=method_label,fontface=face),family=font,size=fs$scatter_label/ggplot2::.pt,
      seed=20261203,max.overlaps=Inf,max.time=Inf,max.iter=50000,box.padding=.30,point.padding=.45,point.size=3,
      min.segment.length=.15,segment.color='#999999',segment.size=.3,xlim=label_x,ylim=label_y)+
    ggplot2::annotate('text',x=oracle_x,y=oracle_y,hjust=1,vjust=1,label=sprintf('Oracle benchmark: %.3f',overall$oracle_benchmark_auroc[1]),
      family=font,fontface='italic',size=fs$annotation/ggplot2::.pt)+
    ggplot2::annotate('text',x=reference_x,y=reference_y,hjust=1,label=sprintf('All-features LR: %.3f',overall$all_features_lr_auroc[1]),family=font,size=fs$annotation/ggplot2::.pt)+
    ggplot2::scale_x_continuous(breaks=if(prepared$full) c(.45,.55,.65,.75) else pretty(xr,4),labels=function(x) sprintf('%.2f',x))+
    ggplot2::scale_y_continuous(breaks=if(prepared$full) c(.76,.78,.80,.82) else pretty(yr,4),labels=function(x) sprintf('%.2f',x))+
    ggplot2::coord_cartesian(xlim=xr,ylim=yr,expand=FALSE)+
    ggplot2::labs(title=bquote(bold('e Overall recovery vs. prediction')),x='Overall mean support-set F1',y='Overall mean test LR AUROC')+base_theme
  setting <- prepared$setting_means
  f_left <- if(prepared$full) .12 else min(.12,min(setting$mean_f1)-.05)
  method_x <- if(prepared$full) .10 else f_left-.02
  f <- ggplot2::ggplot(overall,ggplot2::aes(y=y))+
    ggplot2::geom_vline(xintercept=.70,color='#CCCCCC',linetype='dashed',linewidth=.3)+
    ggplot2::geom_segment(ggplot2::aes(x=min_setting_f1,xend=max_setting_f1,yend=y,color=method,linewidth=method))+
    ggplot2::scale_linewidth_manual(values=setNames(ifelse(methods==highlight,.8,.45),methods),guide='none')+
    ggplot2::geom_point(data=setting,ggplot2::aes(x=mean_f1,color=method,shape=case_id),size=2.0,stroke=.6)+
    ggplot2::scale_shape_manual(values=c(A=1,B=2,C=0,D=5),name='Setting')+
    ggplot2::geom_point(ggplot2::aes(x=overall_f1,color=method),shape=18,size=2.6)+
    ggplot2::geom_text(ggplot2::aes(x=1.06,label=sprintf('%.2f',mean_rank),fontface=face),color=ifelse(overall$method==highlight,'#084081','#222222'),family=font,size=fs$axis_text/ggplot2::.pt)+
    ggplot2::geom_text(ggplot2::aes(x=method_x,label=method_label,fontface=face),hjust=1,family=font,size=fs$axis_text/ggplot2::.pt)+
    ggplot2::annotate('text',x=1.06,y=9.75,label='Rank',family=font,size=fs$axis_title/ggplot2::.pt)+
    ggplot2::scale_color_manual(values=colors,guide='none')+
    ggplot2::scale_x_continuous(breaks=c(.2,.4,.6,.8),labels=function(x) sprintf('%.2f',x))+
    ggplot2::scale_y_continuous(breaks=NULL)+
    ggplot2::coord_cartesian(xlim=c(f_left,1.18),ylim=c(min(overall$y)-.55,10.1),clip='off',expand=FALSE)+
    ggplot2::labs(title=bquote(bold('f Cross-setting performance')),subtitle='and mean rank',x='Setting-level mean support-set F1',y=NULL)+base_theme+
    ggplot2::theme(plot.subtitle=ggplot2::element_text(size=fs$panel_title,face='bold',margin=ggplot2::margin(b=6)),axis.line.y=ggplot2::element_blank(),axis.ticks.y=ggplot2::element_blank(),
      plot.margin=ggplot2::margin(10,8,6,93),legend.position='bottom',legend.direction='horizontal',
      legend.title=ggplot2::element_text(size=fs$annotation),legend.text=ggplot2::element_text(size=fs$annotation),
      legend.key.width=grid::unit(.3,'cm'),legend.spacing.x=grid::unit(.05,'cm'))+
    ggplot2::guides(shape=ggplot2::guide_legend(nrow=1,override.aes=list(color='#333333')))
  top <- patchwork::wrap_plots(panels,ncol=2,widths=x_right-x_left,guides='collect') & ggplot2::theme(legend.position='bottom')
  bottom <- patchwork::wrap_plots(e,f,ncol=2,widths=c(1.05,1))
  patchwork::wrap_plots(top,bottom,ncol=1,heights=c(1.62,1))
}

plot_main <- function(args=commandArgs(trailingOnly=TRUE)) {
  script <- sub('^--file=','',grep('^--file=',commandArgs(),value=TRUE)[1])
  config <- file.path(dirname(dirname(normalizePath(script))),'simulation_config.yml')
  result <- output <- NULL; allow_partial <- FALSE; i <- 1L
  while(i<=length(args)) {
    flag <- args[i]
    if(flag=='--allow-partial') allow_partial <- TRUE
    else if(flag %in% c('--config','--result-dir','--output-dir') && i<length(args)) {
      i <- i+1L
      if(flag=='--config') config <- args[i] else if(flag=='--result-dir') result <- args[i] else output <- args[i]
    } else stop('Unknown or incomplete argument: ',flag)
    i <- i+1L
  }
  if(is.null(result)) stop('--result-dir is required')
  result <- normalizePath(result,mustWork=TRUE)
  if(is.null(output)) output <- file.path(result,'figures')
  # Resolve a nonexistent output through its nearest existing ancestor, including symlinks.
  canonical <- function(path) {
    suffix <- character()
    while(!file.exists(path)) { suffix <- c(basename(path),suffix); path <- dirname(path) }
    do.call(file.path,as.list(c(normalizePath(path,mustWork=TRUE),suffix)))
  }
  output <- canonical(output)
  if(identical(result,output) || startsWith(result,paste0(sub('/$','',output),'/'))) stop('Output must not equal or contain the result directory')
  cfg <- yaml::read_yaml(config); prepared <- prepare_composite(result,cfg,allow_partial)
  drawing <- cfg$plot; drawing$methods <- cfg$methods; drawing$case_order <- names(cfg$design$cases)
  drawing$risk_order <- cfg$design$bayes_risk; drawing$rho_order <- cfg$design$rho
  dir.create(file.path(output,'source_data'),recursive=TRUE,showWarnings=FALSE)
  for(name in c('support_f1_cells','setting_means','overall_tradeoff_summary')) {
    d <- prepared[[if(name=='support_f1_cells') 'cells' else name]]
    for(column in names(d)[vapply(d,is.numeric,logical(1))]) d[[column]] <- ifelse(is.na(d[[column]]),NA_character_,sprintf('%.17g',d[[column]]))
    utils::write.csv(d,file.path(output,'source_data',paste0(name,'.csv')),row.names=FALSE,na='',fileEncoding='UTF-8')
  }
  ggplot2::ggsave(file.path(output,'support_f1_heatmap.pdf'),composite_plot(prepared,drawing),
    width=drawing$style$width_in,height=drawing$style$height_in,units='in',device=grDevices::cairo_pdf,bg='white')
  pdftools::pdf_convert(file.path(output,'support_f1_heatmap.pdf'),format='png',dpi=drawing$export$dpi,
    filenames=file.path(output,'support_f1_heatmap.png'),verbose=FALSE)
  cat(if(prepared$full) 'Complete formal figure: ' else 'Preliminary figure (available conditions only): ',output,'\n',sep='')
}

if(sys.nframe()==0L) plot_main()
