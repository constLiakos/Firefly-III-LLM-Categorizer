import os
import requests
import re
import argparse
import logging
import json
from datetime import datetime
from dotenv import load_dotenv
from typing import Any, Optional, Literal, List, Dict, Type

from pathlib import Path
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings

from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_community.utilities import SearxSearchWrapper

from jinja2 import Environment, FileSystemLoader, select_autoescape

class AccountsDecision(BaseModel):
    action: Literal["assign", "skip"] = Field(...)
    account_name: Optional[str] = Field(None)
    account_reason: Optional[str] = Field(None)

class CategorizationDecision(BaseModel):
    action: Literal["assign", "skip"] = Field(...)
    category_name: Optional[str] = Field(None)
    category_reason: Optional[str] = Field(None)

class BatchAccountsResponse(BaseModel):
    decisions: List[AccountsDecision] = Field(...)

class BatchCategorizationResponse(BaseModel):
    decisions: List[CategorizationDecision] = Field(...)

class WebSearchResponse(BaseModel):
    query: str = Field(...)


script_dir = Path(__file__).resolve().parent
root_dir = script_dir.parent
env_file_path = root_dir / ".env"
rules_file_path = root_dir / "rules" / "rules.json"

class AppConfig(BaseSettings):
    firefly_api_url: Optional[str] = None
    firefly_api_token: Optional[SecretStr] = None
    default_currency: str = "EUR"
    use_llm: bool = False
    llm_api_key: Optional[SecretStr] = None
    llm_model_name: Optional[str] = None
    llm_provider_base_url: Optional[str] = None
    llm_batch_size: int = 10
    searxng_base_url: str = ""
    limit: int = 0
    set_accounts: bool = False
    set_categories: bool = False

    class Config:
        env_file = env_file_path
        env_file_encoding = 'utf-8'


class FireflyCategorizer:
    PROMPT_FILES = {
        'SYSTEM': 'prompt-system.md',
        'ASSIGN_ACCOUNTS': 'prompt-assign-accounts.j2',
        'ASSIGN_CATEGORIES': 'prompt-assign-categories.j2',
    }

    def __init__(self, config: AppConfig):
        self.config = config
        self.api_url = self.config.firefly_api_url.rstrip('/')
        api_token = self.config.firefly_api_token.get_secret_value() if self.config.firefly_api_token else ""
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        self.expense_accounts: Dict[str, str] = {}
        self.categories: Dict[str, str] = {}
        self.rules_file_path = rules_file_path
        self.rules: Dict[str, Any] = {}

        script_dir = os.path.dirname(os.path.realpath(__file__))
        prompts_dir = os.path.join(script_dir, "prompts")

        self.jinja_env = Environment(
            loader = FileSystemLoader(prompts_dir),
            autoescape=select_autoescape()
        )

        if self.config.searxng_base_url:
            self.search_wrapper = SearxSearchWrapper(searx_host=self.config.searxng_base_url, k=5)
        else:
            self.search_wrapper = None

        self._load_rules()

        self.llm_agent_assign_accounts = None
        self.llm_agent_assign_categories = None
        
        self.prefix_pattern = re.compile(r'^(paypal\s*\*|pp\*|stripe\*|sq\*|amz\*|amznpmts\*)\s*', re.IGNORECASE)
        
        if self.config.use_llm:
            system_prompt_template = self.jinja_env.get_template(self.PROMPT_FILES['SYSTEM'])
            system_prompt = system_prompt_template.render()

            self.llm_agent_assign_accounts = self._create_llm_agent(system_prompt, BatchAccountsResponse)
            self.llm_agent_assign_categories = self._create_llm_agent(system_prompt, BatchCategorizationResponse)

    def search_web(self, query:str):
        """Search the Web for missing knowledge..."""
        if not hasattr(self, 'search_wrapper') or not self.search_wrapper:
            return "Search is disabled because SEARXNG_BASE_URL is not set."
        try:
            result = self.search_wrapper.run(query)
            return result
        except Exception as e:
            return f"Error during search: {str(e)}"
        
    def _load_rules(self):
        try:
            with open(self.rules_file_path, 'r', encoding='utf-8') as f:
                self.rules = json.load(f)
            logging.info(f"✅ Loaded {len(self.rules)} rules from: '{self.rules_file_path}'.")
        except FileNotFoundError:
            logging.warning(f"Rules file: '{self.rules_file_path}' NOT found, a new one will be created.")
        except json.JSONDecodeError:
            logging.error(f"Error while reading rules file '{self.rules_file_path}'. Script will run without any rules.")
            self.rules = {}

    def _save_rules(self):
        try:
            with open(self.rules_file_path, 'w', encoding='utf-8') as f:
                json.dump(self.rules, f, indent=4, ensure_ascii=False)
            logging.info(f"💾 Rules Successfully saved at: '{self.rules_file_path}'.")
        except Exception as e:
            logging.error(f"Error saving the rules: {e}")

    def _normalize_description(self, description: str) -> str:
        cleaned_desc = self.prefix_pattern.sub('', description)
        return cleaned_desc.lower().strip()

    def _create_llm_agent(self, system_prompt:str, response_model: Type[BaseModel]):
        if not self.config.llm_api_key or not self.config.llm_model_name:
            raise ValueError("LLM_API_KEY and LLM_MODEL_NAME are required to create an agent.")

        logging.info(f"🚀 Initialization of LLM chain with model: {self.config.llm_model_name} (Batch Structured Output)...")

        model = ChatOpenAI(
            api_key=self.config.llm_api_key,
            model=self.config.llm_model_name,
            base_url=self.config.llm_provider_base_url
        )

        web_search_tool = StructuredTool.from_function(
            func=self.search_web,
            name="web_search",
            description=""" Search the Web for missing knowledge, for example: company names, and descriptions that will help with categorization. Query should be like this: '<keywords>'
                            Args:
                                query: Search terms to look for
                            """
        )

        store = InMemoryStore()

        agent = create_agent(
            model,
            tools=[web_search_tool],
            system_prompt=system_prompt,
            response_format=ToolStrategy(response_model or WebSearchResponse),
            store=store,
        )

        logging.info("   ✅ LLM chain (Batch Structured) is ready.")
        return agent
    
    def _fetch_all_expense_accounts(self):
        logging.info("1. Load all valid expense accounts...")
        page = 1
        all_accounts = {}
        while True:
            try:
                logging.info(f"   - Loading page {page}...")
                response = requests.get(f"{self.api_url}/api/v1/accounts?type=expense&page={page}", headers=self.headers)
                response.raise_for_status()
                response_data = response.json()
                accounts_on_page = {
                    acc['attributes']['name']: acc['id']
                    for acc in response_data['data']
                    if acc['attributes']['name'] != '(no name)'
                }
                all_accounts.update(accounts_on_page)
                pagination_info = response_data['meta']['pagination']
                if pagination_info['current_page'] >= pagination_info['total_pages']:
                    break
                page += 1
            except requests.exceptions.RequestException as e:
                logging.error(f"   Error while loading page: {page}: {e}")
                return False
        self.expense_accounts = all_accounts
        logging.info(f"   Loading Completed. Found in total: {len(self.expense_accounts)} valid expense accounts.")
        return True
    
    def _fetch_all_categories(self):
        logging.info("1. Load all valid categories...")
        page = 1
        all_categories = {}
        while True:
            try:
                response = requests.get(f"{self.api_url}/api/v1/categories?page={page}", headers=self.headers)
                response.raise_for_status()
                response_data = response.json()
                categories = {
                    cat['attributes']['name']: cat['id']
                    for cat in response_data['data']
                    if cat['attributes']['name'] != '(no name)'
                }
                all_categories.update(categories)
                pagination_info = response_data['meta']['pagination']
                if pagination_info['current_page'] >= pagination_info['total_pages']:
                    break
                page += 1
            except requests.exceptions.RequestException as e:
                logging.error(f"   Error while loading page: {page}: {e}")
                return False
        self.categories = all_categories
        logging.info(f"   Loading Completed. Found in total: {len(self.categories)} valid categories.")
        return True

    def _get_transactions_missing_destination_account(self):
        logging.info("2. Search transactions with missing destination account...")
        all_transactions = []
        page = 1
        while True:
            try:
                logging.info(f"   - Load results page {page}...")
                params = {'query': 'destination_account_is:"(no name)"', 'page': page}
                response = requests.get(f"{self.api_url}/api/v1/search/transactions", headers=self.headers, params=params)
                response.raise_for_status()
                response_data = response.json()
                all_transactions.extend(response_data['data'])
                pagination_info = response_data['meta']['pagination']
                if pagination_info['current_page'] >= pagination_info['total_pages']:
                    break
                page += 1
            except requests.exceptions.RequestException as e:
                logging.error(f"   Error while loading transactions: {e}")
                return []
        logging.info(f"   Found {len(all_transactions)} transactions with missing destination account.")
        return all_transactions
    
    def _get_transactions_missing_category(self):
        logging.info("2. Search transactions with missing category...")
        all_transactions = []
        page = 1
        while True:
            try:
                logging.info(f"   - Load results page {page}...")
                params = {'query': 'has_any_category:"false"', 'page': page}
                response = requests.get(f"{self.api_url}/api/v1/search/transactions", headers=self.headers, params=params)
                response.raise_for_status()
                response_data = response.json()
                all_transactions.extend(response_data['data'])
                pagination_info = response_data['meta']['pagination']
                if pagination_info['current_page'] >= pagination_info['total_pages']:
                    break
                page += 1
            except requests.exceptions.RequestException as e:
                logging.error(f"   Error while loading transactions: {e}")
                return []
        logging.info(f"   Found {len(all_transactions)} transactions with missing category.")
        return all_transactions
    
    def _get_batch_accounts_decisions(self, batch_of_txs: List[dict], prompt_file) -> List[AccountsDecision]:
        if not self.config.use_llm or not self.llm_agent_assign_accounts:
            return []

        logging.info(f"   🤖 Call LLM to deside about the the destination account of {len(batch_of_txs)} transactions...")
        
        tx_data_for_prompt = []
        for tx_data in batch_of_txs:
            split_data = tx_data['attributes']['transactions'][0]
            tx_data_for_prompt.append({
                "description": split_data['description']
            })
        
        try:
            existing_accounts_str = "\n".join([f"- {name}" for name in self.expense_accounts.keys()])
            prompt_template = self.jinja_env.get_template(prompt_file)
            query = prompt_template.render(transactions=tx_data_for_prompt, existing_accounts=existing_accounts_str)

            response = self.llm_agent_assign_accounts.invoke(
                {"messages": [{"role": "user", "content": query}]})
                
            if 'structured_response' in response:
                logging.info(f"   ✅ LLM Returned {len(response['structured_response'].decisions)} decisions.")
                return response["structured_response"].decisions
            else:
                logging.info(f"   ❌ LLM Returned  NO structured response for Exisisting Accounts.")
                return []
            
        except Exception as e:
            logging.error(f"   ⚠️ Error while group calling LLM: {e}. Group will be skipped.")
            return [AccountsDecision(action="skip", reason=f"LLM batch call failed: {e}") for _ in batch_of_txs]
    
    def _get_batch_categorization_decisions(self, batch_of_txs: List[dict], prompt_file) -> List[CategorizationDecision]:
        if not self.config.use_llm or not self.llm_agent_assign_categories:
            return []
        
        logging.info(f"   🤖 Call LLM to deside about the category of {len(batch_of_txs)} transactions...")
        
        tx_data_for_prompt = []
        for tx_data in batch_of_txs:
            split_data = tx_data['attributes']['transactions'][0]
            tx_data_for_prompt.append({
                "description": split_data['description']
            })
        
        try:
            categories_str = "\n".join([f"- {name}" for name in self.categories.keys()])
            prompt_template = self.jinja_env.get_template(prompt_file)
            system_prompt = prompt_template.render(transactions=tx_data_for_prompt, categories=categories_str)

            response = self.llm_agent_assign_categories.invoke(
                {"messages": [{"role": "user", "content": system_prompt}]})

            if 'structured_response' in response:
                logging.info(f"   ✅ LLM Returned {len(response['structured_response'].decisions)} decisions.")
                return response["structured_response"].decisions
            else:
                logging.info(f"   ❌ LLM Returned  NO structured response for Categories.")
                return []
            
        except Exception as e:
            logging.error(f"   ⚠️ Error while group calling LLM: {e}. Group will be skipped.")
            return [CategorizationDecision(action="skip", reason=f"LLM batch call failed: {e}") for _ in batch_of_txs]
    
    def _create_expense_account(self, name):
        logging.info(f"   Create new expense account with name: '{name}'")
        payload = {"name": name, "type": "expense", "currency_code": self.config.default_currency}
        try:
            response = requests.post(f"{self.api_url}/api/v1/accounts", headers=self.headers, json=payload)
            response.raise_for_status()
            new_account = response.json()['data']
            account_id = new_account['id']
            logging.info(f"   -> Successfully created! ID: {account_id}")
            self.expense_accounts[name] = account_id
            return account_id
        except requests.exceptions.RequestException as e:
            logging.error(f"   Error while creating account: {e}")
            return None

    def _update_transaction_destination_account(self, transaction_id, splits, destination_id, destination_name):
        logging.info(f"   Update transaction destination account {transaction_id}...")
        for split in splits:
            if split['destination_name'] == '(no name)':
                split['destination_id'] = destination_id
                split['destination_name'] = destination_name
        payload = {"transactions": splits}
        try:
            response = requests.put(f"{self.api_url}/api/v1/transactions/{transaction_id}", headers=self.headers, json=payload)
            response.raise_for_status()
            logging.info(f"   -> Transaction with id: {transaction_id} updated successfully with destination account!")
        except requests.exceptions.RequestException as e:
            logging.error(f"   Error while updating transaction with destination account: {e.response}")

    def _update_transaction_category(self, transaction_id, splits, category_id, category_name):
        logging.info(f"   Update transaction category {transaction_id}...")
        for split in splits:
            if split['category_name'] == None:
                split['category_id'] = category_id
                split['category_name'] = category_name
        payload = {"transactions": splits}
        try:
            response = requests.put(f"{self.api_url}/api/v1/transactions/{transaction_id}", headers=self.headers, json=payload)
            response.raise_for_status()
            logging.info(f"   -> Transaction with id: {transaction_id} updated successfully with category!")
        except requests.exceptions.RequestException as e:
            logging.error(f"   Error while updating transaction with category: {e.response}")


    def _assign_missing_destination_accounts(self, limit=None):
        all_missing_destination_account_txs = self._get_transactions_missing_destination_account()
        if not all_missing_destination_account_txs:
            logging.info("\nNo transactions found with missing destination account.")
            return

        total_found = len(all_missing_destination_account_txs)
        if limit is not None and 0 < limit < total_found:
            logging.warning(f"\n*Warining: The process has been limited in the first {limit} of {total_found} transactions.*")
            all_missing_destination_account_txs = all_missing_destination_account_txs[:limit]
        
        logging.info("   Group transactions based on the description...")
        grouped_txs: Dict[str, List[dict]] = {}
        for tx in all_missing_destination_account_txs:
            description = tx['attributes']['transactions'][0]['description']
            normalized_desc = self._normalize_description(description)
            if normalized_desc not in grouped_txs:
                grouped_txs[normalized_desc] = []
            grouped_txs[normalized_desc].append(tx)
        
        logging.info(f"   Found {len(grouped_txs)} unique transaction descriptions.")
        logging.info("\n3. Beginning of assign missing destination accounts...")
        
        processed_count = 0
        skipped_count = 0
        batch_for_llm = []
        llm_group_map: Dict[str, List[dict]] = {}

        logging.info("   Apply saved rules...")
        for normalized_desc, tx_list in grouped_txs.items():
            if normalized_desc in self.rules:
                rule = self.rules[normalized_desc]
                description_example = tx_list[0]['attributes']['transactions'][0]['description']
                
                action = None
                if isinstance(rule, dict) and 'accounts_action' in rule:
                    action = rule['accounts_action']
                elif isinstance(rule, str):
                    action = 'assign'
                    
                if action == 'assign':
                    account_name = rule['account_name'] if isinstance(rule, dict) else rule
                    logging.info(f"   - Found rule 'assign' for '{description_example}' -> '{account_name}'. Apply at: {len(tx_list)} transactions.")
                    destination_id = self.expense_accounts.get(account_name) or self._create_expense_account(account_name)
                    if destination_id:
                        for tx in tx_list:
                            self._update_transaction_destination_account(tx['id'], tx['attributes']['transactions'], destination_id, account_name)
                        processed_count += len(tx_list)
                
                elif action == 'skip':
                    logging.info(f"   - Found rule 'skip' for '{description_example}'. Skip {len(tx_list)} transactions.")
                    skipped_count += len(tx_list)

            else:
                representative_tx = tx_list[0]
                batch_for_llm.append(representative_tx)
                llm_group_map[normalized_desc] = tx_list
        
        logging.info(f"   -> {processed_count} assigned with destinations and {skipped_count} skipped immediately through rules.")

        if not batch_for_llm:
            logging.info("\nNot any new transactions exist for the LLM to process.")
        elif self.config.use_llm:
            logging.info(f"\n4. Sent {len(batch_for_llm)} unique transactions for the LLM...")
            
            num_llm_batches = (len(batch_for_llm) + self.config.llm_batch_size - 1) // self.config.llm_batch_size
            for i in range(0, len(batch_for_llm), self.config.llm_batch_size):
                sub_batch = batch_for_llm[i:i + self.config.llm_batch_size]
                batch_num = (i // self.config.llm_batch_size) + 1
                logging.info(f"\n--- Process Group LLM {batch_num} / {num_llm_batches} ---")
                
                decisions = self._get_batch_accounts_decisions(sub_batch, "prompt-assign-accounts.j2")

                if len(decisions) != len(sub_batch):
                    logging.error(f"   Confict in the size of LLM: {len(decisions)} resolutions for {len(sub_batch)} transactions. Group is skipped.")
                    for tx_rep in sub_batch:
                        norm_desc = self._normalize_description(tx_rep['attributes']['transactions'][0]['description'])
                        skipped_count += len(llm_group_map[norm_desc])
                    continue
                
                for tx_rep, decision in zip(sub_batch, decisions):
                    original_description = tx_rep['attributes']['transactions'][0]['description']
                    normalized_desc = self._normalize_description(original_description)
                    original_tx_group = llm_group_map[normalized_desc]

                    logging.info(f"\n-> Process result for group: '{original_description}' ({len(original_tx_group)} transactions)")

                    if decision.action == "assign" and decision.account_name:
                        account_name = decision.account_name
                        logging.info(f"   ✅ Result LLM: Map at -> '{account_name}'")
                        destination_id = self.expense_accounts.get(account_name) or self._create_expense_account(account_name)
                        if destination_id:
                            for tx in original_tx_group:
                                self._update_transaction_destination_account(tx['id'], tx['attributes']['transactions'], destination_id, account_name)
                            processed_count += len(original_tx_group)
                            
                            self.rules[normalized_desc] = {"accounts_action": "assign", "account_name": account_name}
                            logging.info(f"   📚 New rule 'assign' added: '{normalized_desc}' -> '{account_name}'")
                    else:
                        reason = decision.account_reason or "No reason provided"
                        logging.info(f"   ⏩ Result of LLM: Skip (Reason: {reason})")
                        skipped_count += len(original_tx_group)
                        
                        self.rules[normalized_desc] = {"accounts_action": "skip", "accounts-reason": reason}
                        logging.info(f"   📚 New rule 'skip' added for: '{normalized_desc}'")

        self._save_rules()
                
        logging.info("\n Proccess Completed.")
        logging.info(f"Sum: {processed_count} transactions updated, {skipped_count} skipped.")

    def _assign_missing_category(self, limit=None):
        all_missing_category_txs = self._get_transactions_missing_category()
        if not all_missing_category_txs:
            logging.info("\nNo transactions found with missing destination account.")
            return

        total_found = len(all_missing_category_txs)
        if limit is not None and 0 < limit < total_found:
            logging.warning(f"\n*Warning: The process has been limited in the first {limit} of {total_found} transactions.*")
            all_missing_category_txs = all_missing_category_txs[:limit]
        
        logging.info("   Group transactions based on the description...")
        grouped_txs: Dict[str, List[dict]] = {}
        for tx in all_missing_category_txs:
            description = tx['attributes']['transactions'][0]['description']
            normalized_desc = self._normalize_description(description)
            if normalized_desc not in grouped_txs:
                grouped_txs[normalized_desc] = []
            grouped_txs[normalized_desc].append(tx)
        
        logging.info(f"   Found {len(grouped_txs)} unique transaction descriptions.")
        logging.info("\n3. Beginning of assign missing category...")
        
        processed_count = 0
        skipped_count = 0
        

        batch_for_llm = []
        llm_group_map: Dict[str, List[dict]] = {}

        logging.info("   Apply saved rules...")
        for normalized_desc, tx_list in grouped_txs.items():
            if normalized_desc in self.rules:
                rule = self.rules[normalized_desc]
                description_example = tx_list[0]['attributes']['transactions'][0]['description']
                
                action = None
                if isinstance(rule, dict) and 'categories_action' in rule:
                    action = rule['categories_action']
                elif isinstance(rule, str):
                    action = 'assign'
                    
                if action == 'assign':
                    category = rule['category_name'] if isinstance(rule, dict) else rule
                    logging.info(f"   - Found rule 'assign' for '{description_example}' -> '{category}'. Apply at: {len(tx_list)} transactions.")
                    category_id = self.categories.get(category)
                    if category_id:
                        for tx in tx_list:
                            self._update_transaction_category(tx['id'], tx['attributes']['transactions'], category_id, category)
                        processed_count += len(tx_list)
                
                elif action == 'skip':
                    logging.info(f"   - Found rule 'skip' for '{description_example}'. Skip {len(tx_list)} transactions.")
                    skipped_count += len(tx_list)

            else:
                representative_tx = tx_list[0]
                batch_for_llm.append(representative_tx)
                llm_group_map[normalized_desc] = tx_list
        
        logging.info(f"   -> {processed_count} assigned with categories and {skipped_count} skipped immediately through rules.")

        if not batch_for_llm:
            logging.info("\nNot any new transactions exist for the LLM to process.")
        elif self.config.use_llm:
            logging.info(f"\n4. Sent {len(batch_for_llm)} unique transactions for the LLM...")
            
            num_llm_batches = (len(batch_for_llm) + self.config.llm_batch_size - 1) // self.config.llm_batch_size
            for i in range(0, len(batch_for_llm), self.config.llm_batch_size):
                sub_batch = batch_for_llm[i:i + self.config.llm_batch_size]
                batch_num = (i // self.config.llm_batch_size) + 1
                logging.info(f"\n--- Process Group LLM {batch_num} / {num_llm_batches} ---")
                
                decisions = self._get_batch_categorization_decisions(sub_batch, "prompt-assign-categories.j2")

                if len(decisions) != len(sub_batch):
                    logging.error(f"   Confict in the size of LLM: {len(decisions)} resolutions for {len(sub_batch)} transactions. Group is skipped.")
                    for tx_rep in sub_batch:
                        norm_desc = self._normalize_description(tx_rep['attributes']['transactions'][0]['description'])
                        skipped_count += len(llm_group_map[norm_desc])
                    continue
                
                for tx_rep, decision in zip(sub_batch, decisions):
                    original_description = tx_rep['attributes']['transactions'][0]['description']
                    normalized_desc = self._normalize_description(original_description)
                    original_tx_group = llm_group_map[normalized_desc]

                    logging.info(f"\n-> Process result for group: '{original_description}' ({len(original_tx_group)} transactions)")

                    if decision.action == "assign" and decision.category_name:
                        category_name = decision.category_name
                        logging.info(f"   ✅ Result LLM: Map at -> '{category_name}'")
                        destination_id = self.categories.get(category_name) # or self._create_expense_account(category_name)
                        if destination_id:
                            for tx in original_tx_group:
                                self._update_transaction_category(tx['id'], tx['attributes']['transactions'], destination_id, category_name)
                            processed_count += len(original_tx_group)
                            
                            self.rules[normalized_desc] = {"categories_action": "assign", "category_name": category_name}
                            logging.info(f"   📚 New rule 'assign' added: '{normalized_desc}' -> '{category_name}'")
                    else:
                        reason = decision.category_reason or "No reason provided"
                        logging.info(f"   ⏩ Result of LLM: Skip (Reason: {reason})")
                        skipped_count += len(original_tx_group)
                        
                        self.rules[normalized_desc] = {"categories_action": "skip", "categories_reason": reason}
                        logging.info(f"   📚 New rule 'skip' added for: '{normalized_desc}'")

        self._save_rules()
                
        logging.info("\n Proccess Completed.")
        logging.info(f"Sum: {processed_count} transactions updated, {skipped_count} skipped.")
    
    def process_transactions(self, limit=None, assign_accounts=False, assign_categories=False):
        if not self._fetch_all_expense_accounts(): return
        if not self._fetch_all_categories(): return

        if assign_accounts:
            self._assign_missing_destination_accounts(limit)
        if assign_categories:
            self._assign_missing_category(limit)


def setup_logging():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_filename = os.path.join(log_dir, f"firefly_llm_categorizer_{date_str}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] - %(message)s",
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )

try:
    from . import __version__
except ImportError:
    __version__ = "0.0.1"

if __name__ == "__main__":
    setup_logging()
    logging.info(f"Starting Firefly III LLM Categorizer v{__version__}")

    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Automatically assign Accounts and Category based on Description on Firefly III.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of transaction to process (0 for unlimited).")
    parser.add_argument("--use-llm", action="store_true", help="Enable LLM processing.")
    parser.add_argument("--set-accounts", action="store_true", help="Try to resolve missing account names")
    parser.add_argument("--set-categories", action="store_true", help="Try to resolve missing categories")
    parser.add_argument(
        "-v", "--version", 
        action="version", 
        version=f"Firefly III LLM Categorizer v{__version__}"
    )
    args = parser.parse_args()

    try:
        config = AppConfig()

        if not config.firefly_api_url or not config.firefly_api_token:
            raise ValueError(
                "Required environment variables FIREFLY_API_URL and FIREFLY_API_TOKEN are not set in .env file."
            )
        
        if args.limit is not None:
            config.limit = args.limit
        if args.use_llm:
            config.use_llm = True
        if args.set_accounts:
            config.set_accounts = True
        if args.set_categories:
            config.set_categories = True
 
        categorizer = FireflyCategorizer(config=config)
        categorizer.process_transactions(limit=args.limit, assign_accounts=args.set_accounts, assign_categories=args.set_categories)
    except ValueError as e:
        logging.error(f"Initialization Error: {e}")
        exit(1)
    except Exception as e:
        logging.critical(f"An unexpected error occurred: {e}")
        exit(1)