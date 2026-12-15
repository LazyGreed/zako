(() => {
  const root=document.documentElement, theme=document.getElementById("docs-theme");
  const setTheme=value=>{ if(!["system","light","dark"].includes(value)) value="system";root.dataset.theme=value;theme.value=value; };
  try { setTheme(localStorage.getItem("zako.theme")||localStorage.getItem("zako.chat.theme")||"system"); } catch {setTheme("system");}
  theme.addEventListener("change",()=>{setTheme(theme.value);try{localStorage.setItem("zako.theme",theme.value)}catch{}});
  window.addEventListener("storage",event=>{if(event.key==="zako.theme")setTheme(event.newValue||"system")});
  const menu=document.getElementById("docs-menu"),nav=document.getElementById("docs-nav");
  menu.addEventListener("click",()=>{const open=nav.classList.toggle("is-open");menu.setAttribute("aria-expanded",String(open));});
  const search=document.getElementById("doc-search");
  if(search) search.addEventListener("input",()=>{const q=search.value.trim().toLowerCase();document.querySelectorAll(".doc-card").forEach(card=>{card.hidden=!card.textContent.toLowerCase().includes(q)});});
  document.querySelectorAll(".copy-code").forEach(button=>button.addEventListener("click",async()=>{
    const content=button.closest(".code-block").querySelector("code").textContent;
    let ok=false;
    if(navigator.clipboard?.writeText)try{await navigator.clipboard.writeText(content);ok=true}catch{}
    if(!ok){const field=document.createElement("textarea");field.value=content;field.style.position="fixed";field.style.opacity="0";document.body.append(field);field.select();try{ok=document.execCommand("copy")}catch{}field.remove();}
    button.textContent=ok?"Copied":"Select text to copy";button.focus();setTimeout(()=>{button.textContent="Copy"},1800);
  }));
})();
