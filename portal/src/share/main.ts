// The public share page (/s#token). No Quasar, router, stores or portal API:
// nothing here can read the portal's token.
import { createApp } from "vue";
import SharePage from "./SharePage.vue";

createApp(SharePage).mount("#share");
